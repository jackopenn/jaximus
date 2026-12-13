import types

import jax
import jax.numpy as jnp
import optax
import pytest
from jax.sharding import AxisType

from runner import make_train_step
from train import _estimate_flops_per_token


def test_grad_norm_is_norm_of_accumulated_gradient():
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))
    weights = {"w": jnp.zeros((2,), dtype=jnp.float32)}
    tx = optax.MultiSteps(optax.sgd(0.1), every_k_schedule=2)
    loss_fn = lambda w, batch: jnp.sum(w["w"] * batch[0].mean(axis=1).astype(jnp.float32))
    train_step, _ = make_train_step(tx, weights, tx.init(weights), loss_fn)

    opt_state = tx.init(weights)
    _, opt_state, _, _ = train_step(weights, opt_state, (jnp.array([[2, 2]]), jnp.zeros((1, 2), jnp.int32)))
    _, _, _, grad_norm = train_step(weights, opt_state, (jnp.array([[0, 0]]), jnp.zeros((1, 2), jnp.int32)))

    assert float(grad_norm) == pytest.approx(float(jnp.linalg.norm(jnp.array([1.0, 1.0]))))


def test_flops_estimate_accounts_for_window_pattern():
    weights = types.SimpleNamespace(embed=jnp.zeros((1,)), size=1)  # single leaf, no non-embedding params
    cfg = dict(num_layers=4, num_attention_heads=1, head_dim=1, max_seq_len=8)
    _, full = _estimate_flops_per_token(types.SimpleNamespace(**cfg), weights)
    _, windowed = _estimate_flops_per_token(types.SimpleNamespace(**cfg, window_pattern="SSSL"), weights)

    assert full == 12 * 4 * 8
    assert windowed == 12 * (4 + 4 + 4 + 8)
