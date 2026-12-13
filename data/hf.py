import grain
import jax
from datasets import load_dataset
from transformers import AutoTokenizer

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
    tokenizer_name=None,
    streaming=True,
    num_proc=None,
    split="train",
    data_files=None,
    pack_documents: bool = False,
):
    if streaming:
        num_proc = None

    num_shards = jax.process_count()
    shard_index = jax.process_index()
    hf_ds = load_dataset(*hf_name, split=split, data_files=data_files, streaming=streaming, num_proc=num_proc)

    slice_after_source = False
    if num_shards > 1:
        ds_n_shards = getattr(hf_ds, "n_shards", None)
        if streaming and ds_n_shards is not None and num_shards > ds_n_shards:
            slice_after_source = True
        else:
            hf_ds = hf_ds.shard(num_shards=num_shards, index=shard_index)

    source = HFStreamingDataSource(hf_ds) if streaming else hf_ds
    map_ds = grain.MapDataset.source(source)
    if slice_after_source:
        map_ds = map_ds[shard_index::num_shards]
    ds = map_ds.to_iter_dataset(read_options=grain.ReadOptions(num_threads=1 if streaming else 16))

    if tokenizer is None and tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    return pack_and_batch(
        ds,
        sequence_length=sequence_length,
        batch_size=batch_size,
        tokenizer=tokenizer,
        pack_documents=pack_documents,
    )
