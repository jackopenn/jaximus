# pyright: reportPossiblyUnboundVariable=false
# ruff: noqa: E402,I001
import os

os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"

import itertools
import time

import jax

if os.environ.get("JAX_MULTIHOST", "0") == "1":
    jax.distributed.initialize()

import numpy as np
import wandb
from jax import numpy as jnp
from jax.experimental import multihost_utils
from jax.sharding import AxisType
from sws import run

from core_eval import evaluate_model
from data.builders import build_dataset, build_tokenizer, has_validation_data
from experiment import cfg_get, load_experiment, make_train_config, validate_optimizer_result
from generate import generate
from parallel import set_sharding_strategy
from runner import (
    Profiler,
    TrainState,
    create_checkpoint_manager,
    make_train_step,
    make_val_step,
    resolve_loss_fn,
    restore_train_state,
    save_train_state,
)
from utils import DummyWandb, MetricLogger, pretty_print_model, pretty_print_samples


def _count_sparse_lookup_params(model_weights):
    """Count embedding / lookup-table params that do not participate in dense matmuls."""
    total = 0
    for path, leaf in jax.tree_util.tree_leaves_with_path(model_weights):
        names = [getattr(p, "name", None) for p in path]
        if names and names[0] in ("embed", "pos_embed", "value_embeds"):
            total += leaf.size
        elif "value_embeddings" in names:
            total += leaf.size
        elif "engram" in names and "embeddings" in names:
            total += leaf.size
    return total


def _estimate_flops_per_token(model_config, model_weights, spec=None):
    if spec is not None and spec.estimate_flops_per_token is not None:
        return spec.estimate_flops_per_token(model_config, model_weights)

    num_params = sum(x.size for x in jax.tree_util.tree_leaves(model_weights))
    num_lookup_params = _count_sparse_lookup_params(model_weights)
    layers = model_config.num_layers
    heads = model_config.num_attention_heads
    head_dim = model_config.head_dim
    seq_len = model_config.max_seq_len

    window_pattern = getattr(model_config, "window_pattern", None)
    if window_pattern:
        pattern = window_pattern.upper()
        char_to_w = {"L": seq_len, "S": seq_len // 2}
        windows = [char_to_w[pattern[i % len(pattern)]] for i in range(layers)]
        windows[-1] = seq_len
        attn_flops = sum(12 * heads * head_dim * min(w, seq_len) for w in windows)
    else:
        window = getattr(model_config, "sliding_window", None) or seq_len
        attn_flops = layers * 12 * heads * head_dim * min(window, seq_len)

    flops = 6 * (num_params - num_lookup_params) + attn_flops
    return num_params, flops


def _make_wandb_run(train_cfg, cfg_dict):
    if not train_cfg.wandb:
        return DummyWandb()
    project_name = train_cfg.wandb_project if train_cfg.wandb_project else "transformers"
    return wandb.init(project=project_name, name=train_cfg.exp_name, config=cfg_dict)


def _maybe_log_model_artifact(wandb_run, checkpoint_dir, step):
    ckpt_path = f"{checkpoint_dir.rstrip('/')}/{step}"
    if checkpoint_dir.startswith("gs://"):
        if isinstance(wandb_run, DummyWandb):
            return
        artifact = wandb.Artifact(name=f"{wandb_run.id}_state", type="checkpoint")
        artifact.add_reference(ckpt_path)
        wandb_run.log_artifact(artifact, aliases=[f"step_{step}"])
        return
    wandb_run.log_artifact(
        ckpt_path,
        name=f"{wandb_run.id}_state",
        type="checkpoint",
        aliases=[f"step_{step}"],
    )


def _next_step_batch(train_iter, accum_steps: int, input_sharding):
    if accum_steps == 1:
        raw = next(train_iter)
    else:
        micro_batches = [next(train_iter) for _ in range(accum_steps)]
        raw = jax.tree.map(lambda *xs: np.stack(xs, axis=0), *micro_batches)
    return jax.tree.map(lambda x: jax.make_array_from_process_local_data(input_sharding, x), raw)


def train(cfg):
    spec = load_experiment(cfg)
    train_cfg = make_train_config(cfg)

    do_val = train_cfg.val_every > 0 or train_cfg.val_at_end
    if do_val:
        if train_cfg.val_batches <= 0:
            raise ValueError(f"Validation enabled but val_batches={train_cfg.val_batches} <= 0")
        if not has_validation_data(cfg):
            raise ValueError("Validation enabled but no validation data is configured")

    mesh = jax.make_mesh((cfg.parallel.data,), ("data",), (AxisType.Explicit,))
    jax.set_mesh(mesh)
    main_process = jax.process_index() == 0
    if main_process:
        print(f"{mesh=}\n")

    tokenizer = build_tokenizer(cfg.data)
    dataset = build_dataset(cfg, split="train", tokenizer=tokenizer)

    if do_val:
        make_val_dataset = lambda: build_dataset(cfg, split="val", tokenizer=tokenizer)

    set_sharding_strategy(cfg.parallel.strategy)
    model_config = cfg.model

    model_forward = spec.make_model_forward(model_config, tokenizer)
    rng = jax.random.PRNGKey(train_cfg.seed)
    model_weights = spec.init_model_weights(model_config, rng)
    tx, schedule_fns = validate_optimizer_result(spec.make_optimizer(cfg), spec.name)
    opt_state = tx.init(model_weights)
    loss_fn = resolve_loss_fn(spec, model_forward, cfg)
    accum_steps = cfg.optimizer.accum_steps

    train_state = TrainState(
        model_weights=model_weights,
        opt_state=opt_state,
        step=jnp.array(1, dtype=jnp.int32),
        rng=rng,
    )
    checkpoint_manager = create_checkpoint_manager(train_cfg.checkpoint.directory, train_cfg.checkpoint.max_to_keep)
    train_state = restore_train_state(checkpoint_manager, train_state, train_cfg.checkpoint.resume_from)
    model_weights = train_state.model_weights
    opt_state = train_state.opt_state
    start_step = int(train_state.step)
    step = start_step
    rng = train_state.rng

    if main_process:
        pretty_print_model(model_weights)

    num_params, num_flops_per_token = _estimate_flops_per_token(model_config, model_weights, spec)
    if main_process:
        print(f"{num_params=}\n{num_flops_per_token=}\nmax_steps={train_cfg.max_steps}\nstart_step={start_step}\n")

    cfg_dict = cfg.to_dict()
    cfg_dict["num_params"] = num_params
    cfg_dict["num_flops_per_token"] = num_flops_per_token
    if main_process:
        wandb_run = _make_wandb_run(train_cfg, cfg_dict)
        train_logger = MetricLogger(
            train_cfg.data.batch_size,
            accum_steps,
            train_cfg.data.sequence_length,
            num_flops_per_token,
            train_cfg.xpu,
            train_cfg.max_steps,
            wandb_run,
            start_step=start_step,
        )
    else:
        wandb_run = DummyWandb()

    profiler = Profiler(train_cfg.profiler, main_process, wandb_run)
    pack_documents = cfg_get(cfg.data, "pack_documents", False)
    train_step, input_sharding = make_train_step(
        tx, model_weights, opt_state, loss_fn, accum_steps=accum_steps, pack_documents=pack_documents
    )
    if do_val:
        val_step, val_input_sharding = make_val_step(model_weights, loss_fn, pack_documents=pack_documents)

        def run_val(weights, log_step):
            val_iter = iter(make_val_dataset())
            val_loss_sum = jnp.zeros(())
            for _ in range(train_cfg.val_batches):
                val_batch = jax.tree.map(
                    lambda x: jax.make_array_from_process_local_data(val_input_sharding, x), next(val_iter)
                )
                val_loss_sum += val_step(weights, val_batch)
            val_loss = float(val_loss_sum) / train_cfg.val_batches
            if main_process:
                print(f"val_loss: {val_loss:.4f}")
                wandb_run.log({"val/loss": val_loss}, step=log_step)

    train_iter = iter(dataset)
    if start_step > 1:
        skip_batches = (start_step - 1) * accum_steps
        if main_process:
            print(f"Resuming at step {start_step}: advancing data iterator by {skip_batches} micro-batches...")
        for _ in itertools.islice(train_iter, skip_batches):
            pass

    while step <= train_cfg.max_steps:
        t0 = time.time()
        batch = _next_step_batch(train_iter, accum_steps, input_sharding)

        profiler.maybe_start(step)
        with jax.profiler.StepTraceAnnotation("train", step_num=step):
            model_weights, opt_state, loss, grad_norm = train_step(model_weights, opt_state, batch)
        profiler.maybe_stop(step)

        step_time = time.time() - t0

        if main_process:
            train_logger.log(
                {
                    "loss": loss,
                    "grad_norm": grad_norm,
                    "step_time": step_time,
                    "step": step,
                    **{name: fn(step - 1) for name, fn in schedule_fns.items()},
                }
            )

        if train_cfg.generate_every > 0 and step % train_cfg.generate_every == 0:
            samples = generate(model_weights, model_config, tokenizer, model_forward)
            if main_process:
                pretty_print_samples(samples)

        if train_cfg.checkpoint.every > 0 and step % train_cfg.checkpoint.every == 0:
            state = TrainState(model_weights=model_weights, opt_state=opt_state, step=jnp.array(step + 1), rng=rng)
            save_train_state(checkpoint_manager, state, step)
            if main_process:
                _maybe_log_model_artifact(wandb_run, train_cfg.checkpoint.directory, step)

        if train_cfg.eval_every > 0 and step % train_cfg.eval_every == 0:
            eval_results = evaluate_model(
                model_weights,
                model_config,
                model_forward,
                tokenizer,
                train_cfg.eval_data_path,
                train_cfg.eval_max_per_task,
                train_cfg.eval_batch_size,
            )
            if main_process:
                wandb_run.log({f"eval/{k}": v for k, v in eval_results["results"].items()}, step=step)
                wandb_run.log({f"eval/centered_{k}": v for k, v in eval_results["centered_results"].items()}, step=step)
                wandb_run.log({"eval/core_metric": eval_results["core_metric"]}, step=step)

        if train_cfg.val_every > 0 and step % train_cfg.val_every == 0:
            run_val(model_weights, step)

        step += 1

    profiler.close()
    multihost_utils.sync_global_devices("loop_complete")

    ran_steps = step > start_step
    already_ckpt = train_cfg.checkpoint.every > 0 and train_cfg.max_steps % train_cfg.checkpoint.every == 0
    if ran_steps and train_cfg.checkpoint_at_end and not already_ckpt:
        state = TrainState(
            model_weights=model_weights, opt_state=opt_state, step=jnp.array(train_cfg.max_steps + 1), rng=rng
        )
        save_train_state(checkpoint_manager, state, train_cfg.max_steps)
        if main_process:
            _maybe_log_model_artifact(wandb_run, train_cfg.checkpoint.directory, train_cfg.max_steps)

    already_val = train_cfg.val_every > 0 and train_cfg.max_steps % train_cfg.val_every == 0
    if ran_steps and train_cfg.val_at_end and not already_val:
        run_val(model_weights, train_cfg.max_steps)

    if ran_steps and train_cfg.eval_at_end:
        eval_results = evaluate_model(
            model_weights,
            model_config,
            model_forward,
            tokenizer,
            train_cfg.eval_data_path,
            -1,
            train_cfg.eval_batch_size,
        )
        if main_process:
            wandb_run.log({f"eval_final/{k}": v for k, v in eval_results["results"].items()}, step=train_cfg.max_steps)
            wandb_run.log(
                {f"eval_final/centered_{k}": v for k, v in eval_results["centered_results"].items()},
                step=train_cfg.max_steps,
            )
            wandb_run.log({"eval_final/core_metric": eval_results["core_metric"]}, step=train_cfg.max_steps)

    if main_process:
        train_logger.flush()
        wandb_run.finish()

    multihost_utils.sync_global_devices("train_complete")


def main(cfg):
    train(cfg)


if __name__ == "__main__":
    run(main)
