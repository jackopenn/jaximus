import importlib

import jax
import jax.numpy as jnp
import pytest
from jax.sharding import AxisType

from experiment import load_experiment
from muon import scale_by_muon
from parallel import l2p, set_sharding_strategy

CONFIG_MODULES = [
    "experiments.canon.config_debug",
    "experiments.engram.config_debug",
    "experiments.engram_lite.config_debug",
    "experiments.nanochat.config_debug",
    "experiments.structure.config",
    "experiments.value_embeddings.config_debug",
]


@pytest.fixture(scope="module", autouse=True)
def _mesh():
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))


def test_l2p_rejects_unknown_axis():
    set_sharding_strategy("dp")
    assert l2p(("batch", None, "act_embed")) == jax.P("data", None, None)
    with pytest.raises(KeyError, match="act_typo"):
        l2p(("batch", "act_typo"))


def test_muon_rejects_unknown_adjust_lr_fn():
    with pytest.raises(ValueError, match="adjust_lr_fn"):
        scale_by_muon(adjust_lr_fn="typo")


@pytest.mark.parametrize("strategy", ["dp", "fsdp"])
@pytest.mark.parametrize("module_name", CONFIG_MODULES)
def test_forward_uses_known_axes(module_name, strategy):
    cfg = importlib.import_module(module_name).get_config().finalize(["parallel.data=1", "model.max_seq_len=8"])
    set_sharding_strategy(strategy)
    spec = load_experiment(cfg)
    weights = spec.init_model_weights(cfg.model, jax.random.PRNGKey(0))
    logits = spec.make_model_forward(cfg.model, tokenizer=None)(jnp.zeros((1, 8), dtype=jnp.int32), weights)
    assert logits.shape == (1, 8, cfg.model.vocab_size)
