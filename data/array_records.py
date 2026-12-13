import os

import grain
import jax

from data.grain_transforms import ParseArrayRecord, pack_and_batch


def get_array_record_dataset(
    path,
    sequence_length,
    batch_size,
    tokenizer=None,
):
    """array records should be in the format of {"tokens": np.array([int])} or {"text": str}"""

    array_files = [f"{path}/{f}" for f in sorted(os.listdir(path)) if f.endswith(".array_record")]

    ds = grain.MapDataset.source(grain.sources.ArrayRecordDataSource(array_files)).map(ParseArrayRecord())

    # tokenizer may be set for eval/generate even when records are already tokenized
    tokenizer = tokenizer if "text" in ds[0] else None

    # shard the dataset, repeat forever like the hf source
    ds = ds[jax.process_index() :: jax.process_count()].repeat()

    return pack_and_batch(ds, sequence_length, batch_size, tokenizer)
