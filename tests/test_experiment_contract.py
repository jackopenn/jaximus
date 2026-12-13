import importlib

import jax
import jax.numpy as jnp
import pytest
from jax.sharding import AxisType

from experiment import load_experiment, make_train_config, validate_optimizer_result
from parallel import set_sharding_strategy
from runner import make_train_step, resolve_loss_fn

CONFIG_MODULES = [
    "experiments.canon.config_debug",
    "experiments.engram.config_debug",
    "experiments.engram_lite.config_debug",
    "experiments.nanochat.config_debug",
    "experiments.structure.config",
    "experiments.value_embeddings.config_debug",
]


def _load_config(module_name, overrides=None):
    overrides = overrides or []
    return importlib.import_module(module_name).get_config().finalize(overrides)


@pytest.fixture(scope="session", autouse=True)
def _mesh():
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))


@pytest.mark.parametrize("module_name", CONFIG_MODULES)
def test_experiment_contract_loads(module_name):
    cfg = _load_config(module_name, ["parallel.data=1"])
    spec = load_experiment(cfg)
    train_cfg = make_train_config(cfg)
    tx, schedule_fns = validate_optimizer_result(spec.make_optimizer(cfg), spec.name)

    assert spec.name == cfg.experiment
    assert callable(spec.init_model_weights)
    assert callable(spec.make_model_forward)
    assert callable(spec.make_optimizer)
    assert tx is not None
    assert isinstance(schedule_fns, dict)
    assert train_cfg.val_every is not None
    assert train_cfg.checkpoint.resume_from is None


@pytest.mark.parametrize("module_name", CONFIG_MODULES)
def test_experiment_forward_smoke(module_name):
    cfg = _load_config(module_name, ["parallel.data=1", "model.max_seq_len=8"])
    set_sharding_strategy(cfg.parallel.strategy)
    spec = load_experiment(cfg)
    weights = spec.init_model_weights(cfg.model, jax.random.PRNGKey(0))
    forward_fn = spec.make_model_forward(cfg.model, tokenizer=None)

    tokens = jnp.arange(8, dtype=jnp.int32).reshape(1, 8) % cfg.model.vocab_size
    logits = forward_fn(tokens, weights)

    assert logits.shape == (1, 8, cfg.model.vocab_size)
    assert bool(jnp.isfinite(logits).all())


def test_train_step_smoke_with_structure_experiment():
    cfg = _load_config(
        "experiments.structure.config",
        [
            "parallel.data=1",
            "model.num_layers=1",
            "model.max_seq_len=16",
            "data.batch_size=1",
            "optimizer.accum_steps=1",
            "max_flops=1e12",
        ],
    )
    set_sharding_strategy(cfg.parallel.strategy)
    spec = load_experiment(cfg)
    weights = spec.init_model_weights(cfg.model, jax.random.PRNGKey(0))
    forward_fn = spec.make_model_forward(cfg.model, tokenizer=None)
    tx, _ = validate_optimizer_result(spec.make_optimizer(cfg), spec.name)
    opt_state = tx.init(weights)
    loss_fn = resolve_loss_fn(spec, forward_fn, cfg)
    train_step, input_sharding = make_train_step(tx, weights, opt_state, loss_fn)

    x = jnp.arange(16, dtype=jnp.int32).reshape(1, 16)
    y = (x + 1) % cfg.model.vocab_size
    batch = jax.tree.map(lambda a: jax.make_array_from_process_local_data(input_sharding, a), (x, y))

    weights, opt_state, loss, grad_norm = train_step(weights, opt_state, batch)

    assert weights is not None
    assert opt_state is not None
    assert bool(jnp.isfinite(loss))
    assert bool(jnp.isfinite(grad_norm))
