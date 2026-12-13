from dataclasses import dataclass
from typing import Optional

import jax
from jax import numpy as jnp


@jax.tree_util.register_dataclass
@dataclass
class RMSNormWeights:
    scale: Optional[jax.Array] = None


@jax.tree_util.register_dataclass
@dataclass
class LayerNormWeights:
    scale: jax.Array
    bias: Optional[jax.Array] = None


@jax.custom_vjp
def _rms_norm_no_weights(x, eps):
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32**2, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms).astype(x.dtype)


def _rms_norm_no_weights_fwd(x, eps):
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32**2, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms).astype(x.dtype), (x_f32, inv_rms)


def _rms_norm_no_weights_bwd(res, grad):
    x_f32, inv_rms = res
    grad_f32 = grad.astype(jnp.float32)
    mean_grad_x = jnp.mean(grad_f32 * x_f32, axis=-1, keepdims=True)
    dx = inv_rms * grad_f32 - x_f32 * (inv_rms**3) * mean_grad_x
    return dx.astype(grad.dtype), None


_rms_norm_no_weights.defvjp(_rms_norm_no_weights_fwd, _rms_norm_no_weights_bwd)


def rms_norm(x, weights, eps):
    """RMSNorm with optional learned scale parameter."""
    out = _rms_norm_no_weights(x, eps)
    if weights is not None and weights.scale is not None:
        out = out * weights.scale.astype(out.dtype)
    return out


def layer_norm(x, weights, eps):
    """LayerNorm with learned scale and optional bias parameters."""
    x_f32 = x.astype(jnp.float32)
    mean = jnp.mean(x_f32, axis=-1, keepdims=True)
    var = jnp.var(x_f32, axis=-1, keepdims=True)
    normalized = (x_f32 - mean) * jax.lax.rsqrt(var + eps)
    normalized = normalized * weights.scale
    if weights.bias is not None:
        normalized = normalized + weights.bias
    return normalized.astype(x.dtype)


def norm(x, weights, eps):
    """Unified norm dispatch based on weights type."""
    if isinstance(weights, RMSNormWeights):
        return rms_norm(x, weights, eps)
    return layer_norm(x, weights, eps)
