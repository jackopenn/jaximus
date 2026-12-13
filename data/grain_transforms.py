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
        bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
        if bos is None:
            raise ValueError("Tokenizer must define bos_token_id or eos_token_id")
        self.bos_token_id = int(bos)

    def map(self, x):
        tokens = self.tokenizer.encode(x["text"], add_special_tokens=False)
        return {"tokens": np.asarray([self.bos_token_id] + tokens, dtype=np.int32)}


class Shift(grain.transforms.Map):
    def __init__(self, pack_documents: bool = False):
        self.pack_documents = pack_documents

    def map(self, x):
        tokens = np.asarray(x["tokens"], dtype=np.int32)
        if self.pack_documents:
            seg_ids = np.asarray(x["tokens_segment_ids"], dtype=np.int32)
            return (tokens[:-1], tokens[1:], seg_ids[:-1])
        return (tokens[:-1], tokens[1:])


def pack_and_batch(ds, sequence_length: int, batch_size: int, tokenizer=None, pack_documents: bool = False):
    """Tokenize (optional), pack into fixed-length sequences, shift, and batch per process."""
    if tokenizer is not None:
        ds = ds.map(Tokenize(tokenizer))

    ds = grain.experimental.ConcatThenSplitIterDataset(
        parent=ds,
        length_struct={"tokens": sequence_length + 1},
    )

    assert batch_size % jax.process_count() == 0, "batch_size must be divisible by process_count"
    local_batch_size = batch_size // jax.process_count()
    return ds.map(Shift(pack_documents=pack_documents)).batch(local_batch_size, drop_remainder=True)
