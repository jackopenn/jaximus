import os

import grain
import jax

from data.grain_transforms import ParseArrayRecord, Shift, Tokenize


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
    if tokenizer and "text" in ds[0]:
        ds = ds.map(Tokenize(tokenizer, prepend_bos=True))

    # shard the dataset, repeat forever like the hf source
    ds = ds[jax.process_index() :: jax.process_count()].repeat()

    ds = grain.experimental.ConcatThenSplitIterDataset(
        parent=ds,
        length_struct={"tokens": sequence_length + 1},
    )

    assert batch_size % jax.process_count() == 0, "batch_size must be divisible by process_count"

    local_batch_size = batch_size // jax.process_count()
    ds = ds.map(Shift()).batch(local_batch_size, drop_remainder=True)

    return ds
