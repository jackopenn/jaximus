import itertools

import jax
import numpy as np


def get_dummy_dataset(max_length: int, batch_size: int, vocab_size: int | None = None):
    """Deterministic infinite next-token batches for trainer smoke tests."""
    assert batch_size % jax.process_count() == 0, "batch_size must be divisible by process_count"
    local_batch_size = batch_size // jax.process_count()
    vocab_size = vocab_size or max_length

    def iterator():
        base = np.arange(local_batch_size * (max_length + 1), dtype=np.int32).reshape(local_batch_size, max_length + 1)
        for offset in itertools.count(start=jax.process_index() * local_batch_size):
            tokens = (base + offset) % vocab_size
            yield tokens[:, :-1], tokens[:, 1:]

    return iterator()
