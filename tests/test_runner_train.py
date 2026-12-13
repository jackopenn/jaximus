import importlib

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.sharding import AxisType

import train as train_mod
from experiment import load_experiment, validate_optimizer_result
from parallel import set_sharding_strategy
from runner import make_train_step, parse_resume_path, resolve_loss_fn
from utils import DummyWandb, MetricLogger


@pytest.fixture(scope="module", autouse=True)
def _mesh():
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))
    set_sharding_strategy("dp")


def test_parse_resume_path_handles_local_and_gcs():
    assert parse_resume_path("gs://trm-jax-123/jaximus/checkpoints/run/5000") == (
        "gs://trm-jax-123/jaximus/checkpoints/run",
        5000,
    )
    assert parse_resume_path("gs://bucket/run/42/") == ("gs://bucket/run", 42)
    assert parse_resume_path("/tmp/ckpts/10") == ("/tmp/ckpts", 10)
    with pytest.raises(ValueError):
        parse_resume_path("gs://bucket/run/latest")


def test_scan_gradient_accumulation_matches_large_batch():
    weights = {"w": jax.random.normal(jax.random.PRNGKey(0), (8, 4), dtype=jnp.float32)}
    tx = optax.sgd(0.1)
    opt_state = tx.init(weights)

    def loss_fn(w, batch):
        x, y = batch
        pred = x.astype(jnp.float32) @ w["w"]
        return jnp.mean((pred - y.astype(jnp.float32)) ** 2)

    step1, sh1 = make_train_step(tx, weights, opt_state, loss_fn, accum_steps=1)
    step2, sh2 = make_train_step(tx, weights, opt_state, loss_fn, accum_steps=2)

    x_full = jax.random.normal(jax.random.PRNGKey(1), (4, 8), dtype=jnp.float32)
    y_full = jax.random.normal(jax.random.PRNGKey(2), (4, 4), dtype=jnp.float32)
    b1 = jax.tree.map(lambda a: jax.make_array_from_process_local_data(sh1, a), (x_full, y_full))
    w1, _, loss1, gnorm1 = step1(weights, opt_state, b1)

    x_micro = np.stack([np.asarray(x_full[:2]), np.asarray(x_full[2:])], axis=0)
    y_micro = np.stack([np.asarray(y_full[:2]), np.asarray(y_full[2:])], axis=0)
    b2 = jax.tree.map(lambda a: jax.make_array_from_process_local_data(sh2, a), (x_micro, y_micro))
    w2, _, loss2, gnorm2 = step2(weights, opt_state, b2)

    assert abs(float(loss1) - float(loss2)) < 1e-5
    assert abs(float(gnorm1) - float(gnorm2)) < 1e-5
    assert float(jnp.max(jnp.abs(w1["w"] - w2["w"]))) < 1e-5


def test_metric_logger_continues_counters_on_resume():
    logger = MetricLogger(
        batch_size=4,
        accum_steps=2,
        sequence_length=16,
        num_flops_per_token=100,
        xpu_name="cpu",
        max_steps=10,
        wandb_run=DummyWandb(),
        start_step=6,
    )
    assert logger.tokens_consumed == 5 * 4 * 2 * 16
    assert logger.total_flops == 5 * 100 * 4 * 2 * 16


def test_train_val_startup_validation_raises_on_zero_val_batches():
    cfg = importlib.import_module("experiments.nanochat.config_debug").get_config().finalize(
        ["parallel.data=1", "data.source=dummy", "val_every=2", "val_batches=0", "max_steps=2"]
    )
    with pytest.raises(ValueError, match="val_batches"):
        train_mod.train(cfg)


def test_train_resume_and_accum_end_to_end(tmp_path):
    ckpt_dir = str(tmp_path / "ckpts")
    common = [
        "parallel.data=1",
        "model.num_layers=1",
        "model.max_seq_len=8",
        "data.source=dummy",
        "data.batch_size=2",
        "optimizer.accum_steps=2",
        "generate_every=-1",
        "val_every=-1",
        "eval_every=-1",
        f"checkpoint_dir={ckpt_dir}",
        "checkpoint_every=1",
        "xpu=cpu",
    ]
    cfg_part1 = importlib.import_module("experiments.nanochat.config_debug").get_config().finalize(
        common + ["max_steps=1"]
    )
    train_mod.train(cfg_part1)
    assert (tmp_path / "ckpts" / "1").exists()

    cfg_part2 = importlib.import_module("experiments.nanochat.config_debug").get_config().finalize(
        common + ["max_steps=2", "resume_from=latest"]
    )
    train_mod.train(cfg_part2)
    assert (tmp_path / "ckpts" / "2").exists()


def test_estimate_flops_excludes_sparse_lookup_tables():
    cfg = importlib.import_module("experiments.engram_lite.config_debug").get_config().finalize(
        ["parallel.data=1", "model.num_layers=2", "model.max_seq_len=32"]
    )
    spec = load_experiment(cfg)
    weights = spec.init_model_weights(cfg.model, jax.random.PRNGKey(0))
    num_params, flops = train_mod._estimate_flops_per_token(cfg.model, weights, spec)
    engram_params = weights.engram.embeddings.size
    assert num_params > engram_params
    # Sparse lookup embeddings must not be counted as 6*N dense matmul FLOPs.
    assert flops < 6 * (num_params - engram_params) + 1e7


def test_accum_steps_works_with_experiment_optimizer():
    cfg = importlib.import_module("experiments.nanochat.config_debug").get_config().finalize(
        ["parallel.data=1", "model.num_layers=1", "model.max_seq_len=8", "data.batch_size=2", "optimizer.accum_steps=2"]
    )
    spec = load_experiment(cfg)
    weights = spec.init_model_weights(cfg.model, jax.random.PRNGKey(0))
    forward_fn = spec.make_model_forward(cfg.model, tokenizer=None)
    tx, _ = validate_optimizer_result(spec.make_optimizer(cfg), spec.name)
    opt_state = tx.init(weights)
    loss_fn = resolve_loss_fn(spec, forward_fn, cfg)
    train_step, sharding = make_train_step(tx, weights, opt_state, loss_fn, accum_steps=2)

    x = np.arange(2 * 2 * 8, dtype=np.int32).reshape(2, 2, 8) % cfg.model.vocab_size
    y = (x + 1) % cfg.model.vocab_size
    batch = jax.tree.map(lambda a: jax.make_array_from_process_local_data(sharding, a), (x, y))
    _, _, loss, grad_norm = train_step(weights, opt_state, batch)
    assert bool(jnp.isfinite(loss))
    assert bool(jnp.isfinite(grad_norm))
