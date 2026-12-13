import importlib

import jax
import optax
import pytest
from jax.sharding import AxisType

from experiment import load_experiment, validate_optimizer_result
from parallel import set_sharding_strategy


@pytest.mark.parametrize(
    "experiment, expected",
    [
        ("canon", "canon"),
        ("value_embeddings", "value_residual_weights"),
        ("engram", "conv_weight"),
        ("engram_lite", "lambdas"),
    ],
)
def test_small_params_use_scalar_group(experiment, expected):
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))
    cfg = importlib.import_module(f"experiments.{experiment}.config_debug").get_config().finalize(["parallel.data=1"])
    set_sharding_strategy(cfg.parallel.strategy)
    spec = load_experiment(cfg)
    weights = spec.init_model_weights(cfg.model, jax.random.PRNGKey(0))
    tx, _ = validate_optimizer_result(spec.make_optimizer(cfg), spec.name)
    adam_state = tx.init(weights)[1].inner_states["scalar"].inner_state[0]
    leaves = jax.tree_util.tree_leaves_with_path(adam_state.mu, is_leaf=lambda x: isinstance(x, optax.MaskedNode))
    paths = [jax.tree_util.keystr(p) for p, leaf in leaves if not isinstance(leaf, optax.MaskedNode)]

    assert paths and all(expected in p for p in paths)
