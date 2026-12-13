# pyright: reportAttributeAccessIssue=false
from functools import partial

import jax
import numpy as np
from jax import numpy as jnp

from parallel import l2p


@partial(jax.jit, static_argnums=(0, 4, 5, 6))
def _sample_batch(forward_fn, weights, tokens, prompt_lens, gen_len, top_k, temperature, key):
    def body_fn(i, carry):
        tokens, pos, key = carry
        key, subkey = jax.random.split(key)

        logits = forward_fn(tokens, weights)
        logits = jnp.take_along_axis(logits, pos[:, None, None], axis=1)[:, 0].astype(jnp.float32) / temperature

        # Top-k filtering
        top_values, _ = jax.lax.top_k(logits, k=top_k)
        threshold = top_values[:, -1:]
        logits = jnp.where(logits < threshold, -jnp.inf, logits)

        # Sample
        next_token = jax.random.categorical(subkey, logits)

        # Update
        pos = pos + 1
        tokens = jnp.where(jnp.arange(tokens.shape[1]) == pos[:, None], next_token[:, None], tokens)

        return tokens, pos, key

    tokens, _, _ = jax.lax.fori_loop(0, gen_len, body_fn, (tokens, prompt_lens - 1, key))
    return tokens


def generate(
    weights,
    model_config,
    tokenizer,
    forward_fn,
    prompts=None,
    max_length=64,
    n_samples=5,
    top_k=10,
    temperature=1.0,
    seed=0,
):
    """Generate text samples. For multi-host: ALL processes must call this, returns results only on main."""
    if prompts is None:
        prompts = [
            "The meaning of life is",
            "Hello, I'm a language model,",
            "5+7=",
            "five plus seven is",
            "The capital of France is",
            "The answer to the ultimate question of life, the universe, and everything is",
            "Once upon a time, there was a",
        ]

    n_devices = jax.device_count()
    main_process = jax.process_index() == 0

    prompt_token_lists = [[tokenizer.bos_token_id] + tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    max_prompt_len = max(len(p) for p in prompt_token_lists)
    gen_len = max_length - max_prompt_len
    if gen_len <= 0:
        raise ValueError(f"max_length ({max_length}) must be > longest prompt ({max_prompt_len})")

    real_batch_size = len(prompts) * n_samples
    pad_samples = (n_devices - real_batch_size % n_devices) % n_devices
    global_batch_size = real_batch_size + pad_samples
    local_batch_size = global_batch_size // jax.process_count()

    # right-pad prompts so every row starts at position 0, repeat n_samples times
    prompt_token_lists = [p for p in prompt_token_lists for _ in range(n_samples)]
    prompt_token_lists.extend([prompt_token_lists[-1]] * pad_samples)
    all_tokens = np.array([p + [tokenizer.bos_token_id] * (max_length - len(p)) for p in prompt_token_lists], np.int32)
    all_lens = np.array([len(p) for p in prompt_token_lists], dtype=np.int32)

    start_idx = jax.process_index() * local_batch_size
    local_slice = slice(start_idx, start_idx + local_batch_size)
    local_indices = np.arange(start_idx, start_idx + local_batch_size, dtype=np.int32)

    tokens = jax.make_array_from_process_local_data(l2p(("batch", "seq")), all_tokens[local_slice])
    prompt_lens = jax.make_array_from_process_local_data(l2p(("batch",)), all_lens[local_slice])
    indices = jax.make_array_from_process_local_data(l2p(("batch",)), local_indices)

    generated = _sample_batch(
        forward_fn, weights, tokens, prompt_lens, gen_len, top_k, temperature, jax.random.PRNGKey(seed)
    )

    all_generated = jax.experimental.multihost_utils.process_allgather(generated, tiled=True)
    all_indices = jax.experimental.multihost_utils.process_allgather(indices, tiled=True)
    if not main_process:
        return None

    all_generated = all_generated[np.argsort(all_indices)][:real_batch_size]
    decoded = [tokenizer.decode(t[: n + gen_len], skip_special_tokens=False) for t, n in zip(all_generated, all_lens)]
    return {prompt: decoded[i * n_samples : (i + 1) * n_samples] for i, prompt in enumerate(prompts)}


if __name__ == "__main__":
    print("Usage: import generate and call generate(weights, model_config, tokenizer)")
