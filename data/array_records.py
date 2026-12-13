import os

import grain
import jax

from data.grain_transforms import ParseArrayRecord, pack_and_batch


def get_array_record_dataset(
    path,
    sequence_length,
    batch_size,
    tokenizer=None,
    pretokenized: bool = False,
    pack_documents: bool = False,
):
    """Load sorted .array_record shards of {'tokens': ...} or {'text': str}."""
    array_files = sorted(f"{path}/{f}" for f in os.listdir(path) if f.endswith(".array_record"))
    if not array_files:
        raise FileNotFoundError(f"No .array_record files found in {path}")

    ds = grain.MapDataset.source(grain.sources.ArrayRecordDataSource(array_files)).map(ParseArrayRecord())
    ds = ds[jax.process_index() :: jax.process_count()]

    return pack_and_batch(
        ds,
        sequence_length=sequence_length,
        batch_size=batch_size,
        tokenizer=None if pretokenized else tokenizer,
        pack_documents=pack_documents,
    )
