import tempfile

import jax
import jax.numpy as jnp
import optax

import runner
from runner import TrainState, create_checkpoint_manager, restore_train_state, save_train_state


def test_train_state_checkpoint_roundtrip_latest():
    weights = {"w": jnp.arange(4, dtype=jnp.float32)}
    tx = optax.sgd(0.1)
    state = TrainState(
        model_weights=weights,
        opt_state=tx.init(weights),
        step=jnp.array(7, dtype=jnp.int32),
        rng=jax.random.PRNGKey(123),
    )

    with tempfile.TemporaryDirectory() as checkpoint_dir:
        manager = create_checkpoint_manager(checkpoint_dir)
        save_train_state(manager, state, 7)
        restored = restore_train_state(manager, state, "latest")

    assert int(restored.step) == 7
    assert jnp.array_equal(restored.model_weights["w"], weights["w"])
    assert jnp.array_equal(restored.rng, state.rng)


def test_manager_for_resume_path_keeps_gs_scheme(monkeypatch):
    monkeypatch.setattr(runner, "create_checkpoint_manager", lambda directory: directory)
    assert runner._manager_for_resume_path("gs://bucket/ckpts/100/") == ("gs://bucket/ckpts", 100)
