import jax
import jax.numpy as jnp
import pytest
from test_experiment_contract import CONFIG_MODULES, _load_config, _mesh  # noqa: F401

from experiment import load_experiment, validate_optimizer_result
from parallel import set_sharding_strategy
from runner import make_train_step, resolve_loss_fn


@pytest.mark.parametrize("module_name", CONFIG_MODULES)
def test_loss_decreases_on_fixed_batch(module_name):
    S = 32
    cfg = _load_config(
        module_name,
        ["parallel.data=1", "model.num_layers=2", f"model.max_seq_len={S}", "optimizer.accum_steps=1", "max_steps=100"],
    )
    set_sharding_strategy(cfg.parallel.strategy)
    spec = load_experiment(cfg)
    weights = spec.init_model_weights(cfg.model, jax.random.PRNGKey(0))
    tx, _ = validate_optimizer_result(spec.make_optimizer(cfg), spec.name)
    opt_state = tx.init(weights)
    loss_fn = resolve_loss_fn(spec, spec.make_model_forward(cfg.model, tokenizer=None), cfg)
    train_step, input_sharding = make_train_step(tx, weights, opt_state, loss_fn)

    tokens = jax.random.randint(jax.random.PRNGKey(1), (2, S + 1), 0, cfg.model.vocab_size)
    batch = jax.tree.map(
        lambda a: jax.make_array_from_process_local_data(input_sharding, a), (tokens[:, :-1], tokens[:, 1:])
    )

    losses = []
    for _ in range(8):
        weights, opt_state, loss, _ = train_step(weights, opt_state, batch)
        losses.append(float(loss))

    assert all(jnp.isfinite(jnp.array(losses))), losses
    assert losses[-1] < 0.9 * losses[0], losses
