import jax
from jax import numpy as jnp

from parallel import l2p

# Stddev of a standard normal truncated to [-2, 2], matching jax.nn.initializers.truncated_normal.
TRUNCATED_NORMAL_STD = 0.87962566103423978


def symmetric_uniform(bound: float):
    """Uniform initializer on [-bound, bound)."""

    def init(key, shape, dtype=jnp.float32, out_sharding=None):
        return jax.random.uniform(key, shape, dtype=dtype, minval=-bound, maxval=bound, out_sharding=out_sharding)

    return init


def corrected_truncated_normal(std: float):
    """Truncated normal initializer corrected so realized stddev equals std."""
    return jax.nn.initializers.truncated_normal(stddev=std / TRUNCATED_NORMAL_STD)


def init_param(key, init_fn, shape, sharding):
    """Initialize a float32 weight array with explicit logical sharding."""
    return init_fn(key, shape, dtype=jnp.float32, out_sharding=None if sharding is None else l2p(sharding))
