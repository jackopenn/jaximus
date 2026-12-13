import os
import subprocess
import sys


def test_all_experiments_train_and_val_under_2device_fsdp():
    script = """
import importlib
import jax
import jax.numpy as jnp
from jax.sharding import AxisType

from experiment import load_experiment, validate_optimizer_result
from parallel import set_sharding_strategy
from runner import make_train_step, make_val_step, resolve_loss_fn

jax.set_mesh(jax.make_mesh((2,), ("data",), (AxisType.Explicit,)))
set_sharding_strategy("fsdp")

CONFIGS = [
    ("experiments.nanochat.config_debug", ["model.num_layers=2"]),
    ("experiments.canon.config_debug", ["model.num_layers=2"]),
    ("experiments.value_embeddings.config_debug", ["model.num_layers=2"]),
    ("experiments.engram.config_debug", ["model.num_layers=4", "model.engram.vocab_size=256"]),
    ("experiments.engram_lite.config_debug", ["model.num_layers=2"]),
    ("experiments.engram_lite.config_debug", ["model.num_layers=2", "model.engram.injection=attention"]),
    ("experiments.structure.config_debug", ["model.num_layers=2"]),
]

base_overrides = [
    "parallel.data=2",
    "parallel.strategy=fsdp",
    "model.max_seq_len=16",
    "model.vocab_size=256",
    "data.batch_size=2",
    "optimizer.accum_steps=1",
]

for module_name, extra in CONFIGS:
    cfg = importlib.import_module(module_name).get_config().finalize(base_overrides + extra)
    spec = load_experiment(cfg)
    weights = spec.init_model_weights(cfg.model, jax.random.PRNGKey(0))
    forward_fn = spec.make_model_forward(cfg.model, tokenizer=None)
    tx, _ = validate_optimizer_result(spec.make_optimizer(cfg), spec.name)
    opt_state = tx.init(weights)
    loss_fn = resolve_loss_fn(spec, forward_fn, cfg)
    train_step, sharding = make_train_step(tx, weights, opt_state, loss_fn)
    val_step, val_sharding = make_val_step(weights, loss_fn)

    x = jnp.arange(32, dtype=jnp.int32).reshape(2, 16) % cfg.model.vocab_size
    y = (x + 1) % cfg.model.vocab_size
    batch = jax.tree.map(lambda a: jax.make_array_from_process_local_data(sharding, a), (x, y))
    weights, opt_state, loss, grad_norm = train_step(weights, opt_state, batch)
    assert bool(jnp.isfinite(loss)), f"{module_name} train loss not finite"
    assert bool(jnp.isfinite(grad_norm)), f"{module_name} grad_norm not finite"

    val_batch = jax.tree.map(lambda a: jax.make_array_from_process_local_data(val_sharding, a), (x, y))
    val_loss = val_step(weights, val_batch)
    assert bool(jnp.isfinite(val_loss)), f"{module_name} val loss not finite"
"""
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
