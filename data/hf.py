import grain
import jax
from datasets import load_dataset

from data.grain_transforms import pack_and_batch


class HFStreamingDataSource(grain.sources.RandomAccessDataSource):
    def __init__(self, iterable_ds):
        self._ds = iterable_ds
        self._it = None
        self._next_record_key = 0

    def __len__(self) -> int:
        return 10_000_000_000

    def __getitem__(self, record_key: int):
        if self._it is None or record_key < self._next_record_key:
            self._it = iter(self._ds)
            self._next_record_key = 0

        item = None
        while self._next_record_key <= record_key:
            try:
                item = next(self._it)
            except StopIteration:
                self._it = iter(self._ds)
                item = next(self._it)
            self._next_record_key += 1
        return item


def get_hf_dataset(
    hf_name,
    sequence_length,
    batch_size,
    tokenizer=None,
    streaming=True,
    num_proc=None,
    split="train",
    data_files=None,
):
    if streaming:
        num_proc = None

    hf_ds = load_dataset(*hf_name, split=split, data_files=data_files, streaming=streaming, num_proc=num_proc)
    if jax.process_count() > 1:
        hf_ds = hf_ds.shard(num_shards=jax.process_count(), index=jax.process_index())

    source = HFStreamingDataSource(hf_ds) if streaming else hf_ds
    ds = grain.MapDataset.source(source).to_iter_dataset(
        read_options=grain.ReadOptions(num_threads=1 if streaming else 16)
    )

    # if no tokenizer, assume already tokenized
    return pack_and_batch(ds, sequence_length, batch_size, tokenizer)
