import importlib

import jax
import jax.numpy as jnp
import pytest
from jax.sharding import AxisType

from experiment import load_experiment, validate_optimizer_result
from parallel import set_sharding_strategy
from runner import make_train_step, resolve_loss_fn
from tests.test_experiment_contract import CONFIG_MODULES


@pytest.fixture(scope="module", autouse=True)
def _mesh():
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))
    set_sharding_strategy("dp")


@pytest.mark.parametrize("module_name", CONFIG_MODULES)
def test_loss_decreases_on_fixed_batch(module_name):
    cfg = importlib.import_module(module_name).get_config().finalize(
        [
            "parallel.data=1",
            "model.num_layers=2",
            "model.max_seq_len=32",
            "model.vocab_size=256",
            "data.batch_size=2",
            "optimizer.accum_steps=1",
            "max_steps=100",
        ]
        + (["model.engram.layer_ids=[1]"] if "engram." in module_name else [])
    )
    set_sharding_strategy(cfg.parallel.strategy)
    spec = load_experiment(cfg)
    weights = spec.init_model_weights(cfg.model, jax.random.PRNGKey(0))
    forward_fn = spec.make_model_forward(cfg.model, tokenizer=None)
    tx, _ = validate_optimizer_result(spec.make_optimizer(cfg), spec.name)
    opt_state = tx.init(weights)
    loss_fn = resolve_loss_fn(spec, forward_fn, cfg)
    train_step, input_sharding = make_train_step(tx, weights, opt_state, loss_fn)

    x = jax.random.randint(jax.random.PRNGKey(7), (2, 32), 0, cfg.model.vocab_size, dtype=jnp.int32)
    y = jnp.roll(x, -1, axis=-1)
    batch = jax.tree.map(lambda a: jax.make_array_from_process_local_data(input_sharding, a), (x, y))

    losses = []
    for _ in range(8):
        weights, opt_state, loss, grad_norm = train_step(weights, opt_state, batch)
        assert bool(jnp.isfinite(loss))
        assert bool(jnp.isfinite(grad_norm))
        losses.append(float(loss))

    assert losses[-1] < 0.9 * losses[0], f"{module_name} did not learn: losses={losses}"
