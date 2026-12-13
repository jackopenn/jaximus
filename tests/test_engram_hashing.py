import jax
import jax.numpy as jnp
from jax.sharding import AxisType

from experiments.engram.config_debug import get_config
from experiments.engram.model import hash_ngrams_multihead, make_model_forward


def test_engram_heads_hash_distinctly():
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))
    cfg = get_config().finalize(["parallel.data=1"])
    engram_cfg = make_model_forward(cfg.model).keywords["engram_cfg"]
    tokens = jax.random.randint(jax.random.PRNGKey(0), (4, 64), 0, cfg.model.vocab_size)
    idx = hash_ngrams_multihead(tokens, engram_cfg)
    local = idx - engram_cfg.head_offsets

    assert len(set(engram_cfg.head_moduli.tolist())) == len(engram_cfg.head_moduli)
    assert jnp.all((local >= 0) & (local < engram_cfg.per_head_vocab))
    for i in range(engram_cfg.n_heads):
        for j in range(i + 1, engram_cfg.n_heads):
            assert not jnp.array_equal(local[..., i], local[..., j])
