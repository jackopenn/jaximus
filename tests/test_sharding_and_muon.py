import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import pytest
from jax.sharding import AxisType
from jax.sharding import PartitionSpec as P

from modelling.layers.norm import RMSNormWeights, rms_norm
from muon import orthogonalize, scale_by_muon
from parallel import l2p, set_sharding_strategy


def test_l2p_raises_on_unknown_axis():
    set_sharding_strategy("fsdp")
    assert l2p(("batch", "seq", None)) == P("data", None, None)
    assert l2p(("batch", "seq", "act_q")) == P("data", None, None)
    with pytest.raises(KeyError, match="typo_axis"):
        l2p(("batch", "typo_axis"))


def test_muon_rejects_unknown_adjust_lr_fn():
    with pytest.raises(ValueError, match="Unknown adjust_lr_fn"):
        scale_by_muon(adjust_lr_fn="invalid")


def test_muon_rejects_1d_array():
    with pytest.raises(ValueError, match="ndim >= 2"):
        orthogonalize(jnp.ones((8,), dtype=jnp.float32), jnp.asarray((3.4445, -4.7750, 2.0315)))


def test_rms_norm_preserves_bf16_with_scale():
    x = jnp.ones((2, 4, 8), dtype=jnp.bfloat16)
    w = RMSNormWeights(scale=jnp.ones((8,), dtype=jnp.float32))
    out = rms_norm(x, w, 1e-6)
    assert out.dtype == jnp.bfloat16


def test_muon_layer_sharding_matches_unsharded_and_guards_2d_sharding():
    script = """
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
from muon import layer_shard_orthogonalize, orthogonalize

mesh = jax.make_mesh((2,), ("data",), (AxisType.Explicit,))
jax.set_mesh(mesh)
coeffs = jnp.asarray((3.4445, -4.7750, 2.0315))
x = jax.random.normal(jax.random.PRNGKey(0), (3, 16, 8), dtype=jnp.float32)

ref = orthogonalize(x, coeffs, ns_steps=5, eps=1e-8)
sharded = jax.device_put(x, NamedSharding(mesh, P(None, "data", None)))
got = layer_shard_orthogonalize(sharded, coeffs, ns_steps=5, eps=1e-8)
assert got.dtype == jnp.float32
assert float(jnp.max(jnp.abs(got - ref))) < 1e-3

mesh2d = jax.make_mesh((2, 1), ("data", "model"), (AxisType.Explicit, AxisType.Explicit))
jax.set_mesh(mesh2d)
x2d = jax.device_put(x, NamedSharding(mesh2d, P(None, "data", "model")))
try:
    layer_shard_orthogonalize(x2d, coeffs, ns_steps=5, eps=1e-8)
    raise AssertionError("Expected ValueError for 2D sharded matrix")
except ValueError:
    pass
"""
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_muon_update_preserves_dtype_on_single_device():
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))
    tx = scale_by_muon(layer_sharding=True)
    params = {"w": jax.random.normal(jax.random.PRNGKey(0), (8, 16), dtype=jnp.float32)}
    state = tx.init(params)
    updates, _ = tx.update(params, state, params)
    assert updates["w"].dtype == jnp.float32
    assert bool(jnp.isfinite(updates["w"]).all())
