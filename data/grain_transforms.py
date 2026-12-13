import pickle

import grain
import jax
import numpy as np


class ParseArrayRecord(grain.transforms.Map):
    def map(self, x):
        return pickle.loads(x)


class Tokenize(grain.transforms.Map):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def map(self, x):
        tokens = self.tokenizer.encode(x["text"], add_special_tokens=False)
        return {"tokens": np.asarray([self.tokenizer.bos_token_id] + tokens, dtype=np.int32)}


class Shift(grain.transforms.Map):
    def map(self, x):
        return (x["tokens"][:-1], x["tokens"][1:])


def pack_and_batch(ds, sequence_length, batch_size, tokenizer=None):
    """Optionally tokenize, pack docs into sequence_length + 1 chunks, shift to (x, y) and batch per host."""
    assert batch_size % jax.process_count() == 0, "batch_size must be divisible by process_count"
    if tokenizer:
        ds = ds.map(Tokenize(tokenizer))
    ds = grain.experimental.ConcatThenSplitIterDataset(parent=ds, length_struct={"tokens": sequence_length + 1})
    return ds.map(Shift()).batch(batch_size // jax.process_count(), drop_remainder=True)
