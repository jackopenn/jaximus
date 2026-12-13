import importlib

import jax
import jax.numpy as jnp
import pytest
from jax.sharding import AxisType

from experiments.canon.model import canon_layer
from experiments.engram.model import EngramConfig, _make_hash_multipliers, hash_ngrams_multihead
from experiments.engram_lite.model import bigram_hash
from experiments.nanochat.model import compute_window_sizes
from modelling.init import corrected_truncated_normal, symmetric_uniform
from parallel import set_sharding_strategy
from scheduler import linear_decay_schedule, muon_momentum_schedule, warmup_stable_decay_schedule


@pytest.fixture(scope="module", autouse=True)
def _mesh():
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))
    set_sharding_strategy("dp")


def test_symmetric_uniform_is_zero_mean():
    w = symmetric_uniform(0.5)(jax.random.PRNGKey(0), (200_000,))
    assert float(w.min()) < -0.49
    assert float(w.max()) > 0.49
    assert abs(float(w.mean())) < 0.01


def test_corrected_truncated_normal_realized_std():
    w = corrected_truncated_normal(0.25)(jax.random.PRNGKey(0), (400_000,))
    assert abs(float(w.std()) - 0.25) < 0.005


def test_canon_layer_matches_causal_reference():
    x = jax.random.normal(jax.random.PRNGKey(0), (2, 6, 4), dtype=jnp.float32)
    kernel = jax.random.normal(jax.random.PRNGKey(1), (3, 4), dtype=jnp.float32)
    out = canon_layer(x, kernel)

    # Reference: h'_t = h_t + sum_{k=0..depth-1} kernel[depth-1-k] * h_{t-k}
    padded = jnp.pad(x, ((0, 0), (2, 0), (0, 0)))
    ref = x + (
        padded[:, 0:6, :] * kernel[0]
        + padded[:, 1:7, :] * kernel[1]
        + padded[:, 2:8, :] * kernel[2]
    )
    assert float(jnp.max(jnp.abs(out - ref))) < 1e-5


def test_engram_multihead_hashes_are_distinct():
    cfg = EngramConfig(
        vocab_size=400,
        head_offsets=jnp.arange(4, dtype=jnp.int32) * 100,
        multipliers=_make_hash_multipliers(4, 3, seed=42),
        ngrams=(2, 3),
        n_heads=2,
        per_head_vocab=100,
        kernel_size=4,
        layer_ids=(1,),
    )
    tokens = jnp.arange(1, 33, dtype=jnp.int32).reshape(2, 16)
    hashes = hash_ngrams_multihead(tokens, cfg)
    assert hashes.shape == (2, 16, 4)
    # Subtract head offsets to compare bucket assignments across heads for the same n-gram.
    head0 = hashes[..., 0]
    head1 = hashes[..., 1] - 100
    assert not bool(jnp.array_equal(head0, head1))


def test_engram_lite_bigram_hash_reserves_zero_and_no_overflow():
    tokens = jnp.array([[100_000, 120_000, 150_000, 99_999]], dtype=jnp.int32)
    h = bigram_hash(tokens, table_size=1000)
    assert int(h.min()) >= 1
    assert int(h.max()) < 1000


def test_engram_lite_attention_mode_has_no_unused_lambdas():
    cfg = importlib.import_module("experiments.engram_lite.config_debug").get_config().finalize(
        ["parallel.data=1", "model.engram.injection=attention"]
    )
    from experiments.engram_lite.model import init_model_weights

    weights = init_model_weights(cfg.model, jax.random.PRNGKey(0))
    assert weights.engram is not None
    assert weights.engram.lambdas is None


def test_nanochat_debug_config_and_window_sizes():
    cfg = importlib.import_module("experiments.nanochat.config_debug").get_config().finalize(["parallel.data=1"])
    assert cfg.optimizer.embed.peak_lr == 0.3
    assert cfg.optimizer.unembed.peak_lr == 0.004
    assert cfg.model.window_pattern == "SSSL"
    assert compute_window_sizes("SSSL", 4, 256) == [128, 128, 128, None]
    assert compute_window_sizes("S", 3, 256) == [128, 128, None]


def test_schedulers_clamp_and_match_jax():
    lr = warmup_stable_decay_schedule(1.0, warmup_steps=10, decay_steps=20, max_steps=100)
    assert lr(0) == 0.0
    assert lr(50) == 1.0
    assert lr(100) == 0.0
    assert lr(150) == 0.0
    for s in (0, 5, 50, 90, 100, 120):
        assert abs(lr(s) - float(lr(jnp.asarray(s)))) < 1e-6

    mom0 = muon_momentum_schedule(0.85, 0.95, warmup_steps=0)
    assert mom0(0) == 0.95
    assert abs(float(mom0(jnp.asarray(0))) - 0.95) < 1e-6

    wd = linear_decay_schedule(0.2, max_steps=10)
    assert wd(0) == 0.2
    assert wd(10) == 0.0
    assert wd(20) == 0.0
