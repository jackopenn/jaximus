import jax
import jax.numpy as jnp
from jax.sharding import AxisType

from experiments.nanochat.config_debug import get_config
from experiments.nanochat.model import init_model_weights


def test_nanochat_init_std_matches_config():
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))
    cfg = get_config().finalize(["parallel.data=1"])
    weights = init_model_weights(cfg.model, jax.random.PRNGKey(0))
    hidden_std = cfg.model.completedp.base_std / cfg.model.completedp.base_width**0.5
    hidden_std *= (cfg.model.hidden_dim / cfg.model.completedp.base_width) ** -0.5

    assert jnp.allclose(weights.embed.std(), cfg.model.completedp.base_embed_std, rtol=0.02)
    assert jnp.allclose(weights.layer_weights[0].attention_weights.q_proj.std(), hidden_std, rtol=0.05)
