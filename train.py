# pyright: reportPossiblyUnboundVariable=false
# ruff: noqa: E402,I001
import os

os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.95"

import time

import jax

if os.environ.get("JAX_MULTIHOST", "0") == "1":
    jax.distributed.initialize()

import wandb
from jax import numpy as jnp
from jax.sharding import AxisType
from sws import run

from data.builders import build_dataset, build_tokenizer, has_validation_data
from eval import evaluate_model
from experiment import load_experiment, make_train_config, validate_optimizer_result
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


def _estimate_flops_per_token(model_config, model_weights):
    num_params = sum(x.size for x in jax.tree_util.tree_leaves(model_weights))
    pos_embed = getattr(model_weights, "pos_embed", None)
    num_embed_params = model_weights.embed.size + (pos_embed.size if pos_embed is not None else 0)
    layers = model_config.num_layers
    heads = model_config.num_attention_heads
    head_dim = model_config.head_dim
    seq_len = model_config.max_seq_len
    window = min(getattr(model_config, "sliding_window", None) or seq_len, seq_len)
    pattern = getattr(model_config, "window_pattern", "L").upper()
    windows = [window // 2 if pattern[i % len(pattern)] == "S" else window for i in range(layers - 1)] + [window]
    flops = 6 * (num_params - num_embed_params) + 12 * heads * head_dim * sum(windows)
    return num_params, flops


def _make_wandb_run(train_cfg, cfg_dict):
    if not train_cfg.wandb:
        return DummyWandb()
    project_name = train_cfg.wandb_project if train_cfg.wandb_project else "transformers"
    return wandb.init(project=project_name, name=train_cfg.exp_name, config=cfg_dict)


def _maybe_log_model_artifact(wandb_run, checkpoint_dir, step):
    wandb_run.log_artifact(
        f"{checkpoint_dir}/{step}",
        name=f"{wandb_run.id}_state",
        type="checkpoint",
        aliases=[f"step_{step}"],
    )


def train(cfg):
    spec = load_experiment(cfg)
    train_cfg = make_train_config(cfg)

    mesh = jax.make_mesh((cfg.parallel.data,), ("data",), (AxisType.Explicit,))
    jax.set_mesh(mesh)
    main_process = jax.process_index() == 0
    if main_process:
        print(f"{mesh=}\n")

    tokenizer = build_tokenizer(cfg.data)
    dataset = build_dataset(cfg, split="train", tokenizer=tokenizer)

    do_val = train_cfg.val_every > 0 and has_validation_data(cfg)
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
    step = int(train_state.step)
    rng = train_state.rng

    if main_process:
        pretty_print_model(model_weights)

    num_params, num_flops_per_token = _estimate_flops_per_token(model_config, model_weights)
    if main_process:
        print(f"{num_params=}\n{num_flops_per_token=}\nmax_steps={train_cfg.max_steps}\nstart_step={step}\n")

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
            step,
        )
    else:
        wandb_run = DummyWandb()

    profiler = Profiler(train_cfg.profiler, main_process, wandb_run)
    train_step, input_sharding = make_train_step(tx, model_weights, opt_state, loss_fn)
    if do_val:
        val_step, val_input_sharding = make_val_step(model_weights, loss_fn)

    train_iter = iter(dataset)
    micro_step = (step - 1) * accum_steps
    if micro_step > 0:
        if main_process:
            print(f"skipping {micro_step} batches to resume data stream at step {step}")
        for _ in range(micro_step):
            next(train_iter)
    loss_sum = 0.0
    t0 = time.time()
    while step <= train_cfg.max_steps:
        batch = jax.tree.map(lambda x: jax.make_array_from_process_local_data(input_sharding, x), next(train_iter))

        profiler.maybe_start(micro_step)
        with jax.profiler.StepTraceAnnotation("train", step_num=step):
            model_weights, opt_state, loss, grad_norm = train_step(model_weights, opt_state, batch)
        profiler.maybe_stop(micro_step)
        loss_sum += loss

        micro_step += 1
        if micro_step % accum_steps != 0:
            continue

        step_time = time.time() - t0

        if main_process:
            train_logger.log(
                {
                    "loss": loss_sum / accum_steps,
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

        if do_val and step % train_cfg.val_every == 0:
            val_iter = iter(make_val_dataset())
            val_loss_sum = jnp.zeros(())
            for _ in range(train_cfg.val_batches):
                val_batch = jax.tree.map(
                    lambda x: jax.make_array_from_process_local_data(val_input_sharding, x), next(val_iter)
                )
                val_loss_sum += val_step(model_weights, val_batch)
            val_loss = float(val_loss_sum) / train_cfg.val_batches
            if main_process:
                print(f"val_loss: {val_loss:.4f}")
                wandb_run.log({"val/loss": val_loss}, step=step)

        loss_sum = 0.0
        t0 = time.time()
        step += 1

    profiler.close()
    jax.experimental.multihost_utils.sync_global_devices("loop_complete")

    if train_cfg.checkpoint.every > 0 and checkpoint_manager.latest_step() != train_cfg.max_steps:
        state = TrainState(
            model_weights=model_weights, opt_state=opt_state, step=jnp.array(train_cfg.max_steps + 1), rng=rng
        )
        save_train_state(checkpoint_manager, state, train_cfg.max_steps)
        if main_process:
            _maybe_log_model_artifact(wandb_run, train_cfg.checkpoint.directory, train_cfg.max_steps)

    if do_val and train_cfg.max_steps % train_cfg.val_every != 0:
        val_iter = iter(make_val_dataset())
        val_loss_sum = jnp.zeros(())
        for _ in range(train_cfg.val_batches):
            val_batch = jax.tree.map(
                lambda x: jax.make_array_from_process_local_data(val_input_sharding, x), next(val_iter)
            )
            val_loss_sum += val_step(model_weights, val_batch)
        val_loss = float(val_loss_sum) / train_cfg.val_batches
        if main_process:
            print(f"val_loss: {val_loss:.4f}")
            wandb_run.log({"val/loss": val_loss}, step=train_cfg.max_steps)

    if train_cfg.eval_every > 0:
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

    jax.experimental.multihost_utils.sync_global_devices("train_complete")


def main(cfg):
    train(cfg)


if __name__ == "__main__":
    run(main)
