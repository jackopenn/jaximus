import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

import jax
import optax
import orbax.checkpoint as ocp
from jax import numpy as jnp
from jax.sharding import reshard

from parallel import l2p


@jax.tree_util.register_dataclass
@dataclass
class TrainState:
    model_weights: Any
    opt_state: Any
    step: jax.Array
    rng: jax.Array


def make_default_loss_fn(forward_fn: Callable):
    def loss_fn(model_weights, batch):
        if len(batch) == 3:
            x, y, mask = batch
        else:
            x, y = batch
            mask = None
        logits = forward_fn(x, model_weights, mask=mask)
        losses = optax.softmax_cross_entropy_with_integer_labels(logits, y)
        losses = reshard(losses, l2p(("batch", "seq")))
        return jnp.mean(losses)

    return loss_fn


def resolve_loss_fn(spec, forward_fn, cfg):
    if spec.make_loss_fn is None:
        return make_default_loss_fn(forward_fn)
    return spec.make_loss_fn(forward_fn, cfg)


def make_train_step(optimizer, model_weights, opt_state, loss_fn, accum_steps: int = 1, pack_documents: bool = False):
    if accum_steps < 1:
        raise ValueError(f"accum_steps must be >= 1, got {accum_steps}")

    model_weights_sharding = jax.tree.map(lambda x: x.sharding, model_weights)
    opt_state_sharding = jax.tree.map(lambda x: x.sharding, opt_state)
    n_fields = 3 if pack_documents else 2

    if accum_steps == 1:
        input_sharding = l2p(("batch", "seq"))
        batch_sharding = (input_sharding,) * n_fields

        @jax.jit(
            in_shardings=(model_weights_sharding, opt_state_sharding, batch_sharding),
            out_shardings=(model_weights_sharding, opt_state_sharding, None, None),
        )
        def train_step(model_weights, opt_state, batch):
            loss, grads = jax.value_and_grad(loss_fn)(model_weights, batch)
            updates, opt_state = optimizer.update(grads, opt_state, model_weights)
            return optax.apply_updates(model_weights, updates), opt_state, loss, optax.global_norm(grads)

        return train_step, input_sharding

    input_sharding = l2p((None, "batch", "seq"))
    batch_sharding = (input_sharding,) * n_fields

    @jax.jit(
        in_shardings=(model_weights_sharding, opt_state_sharding, batch_sharding),
        out_shardings=(model_weights_sharding, opt_state_sharding, None, None),
    )
    def train_step(model_weights, opt_state, micro_batches):
        def accum_body(carry, micro_batch):
            loss_sum, grad_sum = carry
            loss, grads = jax.value_and_grad(loss_fn)(model_weights, micro_batch)
            grad_sum = jax.tree.map(lambda a, b: a + b, grad_sum, grads)
            return (loss_sum + loss, grad_sum), None

        init_carry = (jnp.zeros((), dtype=jnp.float32), jax.tree.map(jnp.zeros_like, model_weights))
        (loss_sum, grad_sum), _ = jax.lax.scan(accum_body, init_carry, micro_batches)
        loss = loss_sum / accum_steps
        grads = jax.tree.map(lambda g: g / accum_steps, grad_sum)
        updates, opt_state = optimizer.update(grads, opt_state, model_weights)
        return optax.apply_updates(model_weights, updates), opt_state, loss, optax.global_norm(grads)

    return train_step, input_sharding


def make_val_step(model_weights, loss_fn, pack_documents: bool = False):
    model_weights_sharding = jax.tree.map(lambda x: x.sharding, model_weights)
    input_sharding = l2p(("batch", "seq"))
    batch_sharding = (input_sharding,) * (3 if pack_documents else 2)

    @jax.jit(in_shardings=(model_weights_sharding, batch_sharding), out_shardings=None)
    def val_step(model_weights, batch):
        return loss_fn(model_weights, batch)

    return val_step, input_sharding


def resolve_checkpoint_dir(checkpoint_dir: str) -> str:
    if checkpoint_dir.startswith("gs://"):
        return checkpoint_dir
    return os.path.join(os.getcwd(), checkpoint_dir)


def create_checkpoint_manager(checkpoint_dir: str, max_to_keep: int = 1) -> ocp.CheckpointManager:
    checkpoint_dir = resolve_checkpoint_dir(checkpoint_dir)
    if jax.process_index() == 0 and not checkpoint_dir.startswith("gs://"):
        os.makedirs(checkpoint_dir, exist_ok=True)
    return ocp.CheckpointManager(
        checkpoint_dir,
        options=ocp.CheckpointManagerOptions(max_to_keep=max_to_keep, cleanup_tmp_directories=True),
    )


def parse_resume_path(resume_from: str) -> tuple[str, int]:
    """Split a local or gs:// checkpoint step path into (parent_dir, step)."""
    cleaned = resume_from.rstrip("/")
    if "/" not in cleaned:
        raise ValueError("resume_from path must point to a numeric Orbax checkpoint step directory")
    parent, step_str = cleaned.rsplit("/", 1)
    if not parent or parent == "gs:/":
        raise ValueError(f"Invalid resume_from path: {resume_from!r}")
    try:
        step = int(step_str)
    except ValueError as exc:
        raise ValueError("resume_from path must point to a numeric Orbax checkpoint step directory") from exc
    return parent, step


def _manager_for_resume_path(resume_from: str) -> tuple[ocp.CheckpointManager, int]:
    parent, step = parse_resume_path(resume_from)
    return create_checkpoint_manager(parent), step


def restore_train_state(
    checkpoint_manager: ocp.CheckpointManager,
    state: TrainState,
    resume_from: str | None,
) -> TrainState:
    if resume_from is None:
        return state
    if resume_from == "latest":
        step = checkpoint_manager.latest_step()
        if step is None:
            raise FileNotFoundError("resume_from='latest' requested, but no checkpoint exists")
        manager = checkpoint_manager
    else:
        manager, step = _manager_for_resume_path(resume_from)

    restored = manager.restore(step, args=ocp.args.StandardRestore(state))
    return restored


def save_train_state(checkpoint_manager: ocp.CheckpointManager, state: TrainState, step: int) -> None:
    checkpoint_manager.save(step, args=ocp.args.StandardSave(state))
    checkpoint_manager.wait_until_finished()


class Profiler:
    def __init__(self, cfg, main_process: bool, wandb_run: Any):
        self.cfg = cfg
        self.main_process = main_process
        self.wandb_run = wandb_run
        self.active = False
        self.profile_dir = None
        self.options = None

        if not (main_process and cfg.enabled):
            return

        os.makedirs(cfg.directory, exist_ok=True)
        self.profile_dir = os.path.join(cfg.directory, datetime.now().strftime("%Y%m%d_%H%M%S"))
        self.options = jax.profiler.ProfileOptions()
        self.options.host_tracer_level = 3
        if jax.default_backend() == "gpu":
            self.options.gpu_enable_nvtx_tracking = True
            self.options.gpu_enable_cupti_activity_graph_trace = True
            self.options.gpu_dump_graph_node_mapping = True

    def maybe_start(self, step: int) -> None:
        if self.profile_dir is None or self.active or step != self.cfg.start_step:
            return
        jax.profiler.start_trace(self.profile_dir, profiler_options=self.options)
        self.active = True

    def maybe_stop(self, step: int) -> None:
        if not self.active or step != self.cfg.stop_step:
            return
        jax.profiler.stop_trace()
        self.active = False
        self.wandb_run.log_artifact(os.path.abspath(self.profile_dir), name=f"{self.wandb_run.id}_profile", type="profile")

    def close(self) -> None:
        if self.active:
            jax.profiler.stop_trace()
            self.active = False
