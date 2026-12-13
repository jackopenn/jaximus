import pickle

import numpy as np
import pytest

from data.array_records import get_array_record_dataset
from data.grain_transforms import Tokenize

BOS = 99


class FakeTokenizer:
    bos_token_id = BOS

    def encode(self, text, add_special_tokens=True):
        return ([BOS] if add_special_tokens else []) + [ord(c) for c in text]


def write_records(path, records):
    ArrayRecordWriter = pytest.importorskip("array_record.python.array_record_module").ArrayRecordWriter
    writer = ArrayRecordWriter(str(path), "group_size:1")
    for r in records:
        writer.write(pickle.dumps(r))
    writer.close()


def test_tokenize_prepends_single_bos():
    assert Tokenize(FakeTokenizer()).map({"text": "ab"})["tokens"].tolist() == [BOS, ord("a"), ord("b")]


def test_array_records_pretokenized_with_tokenizer_set(tmp_path):
    write_records(tmp_path / "a.array_record", [{"tokens": [BOS, 1, 2, 3]}, {"tokens": [BOS, 4, 5]}])
    x, y = next(iter(get_array_record_dataset(str(tmp_path), 3, 1, tokenizer=FakeTokenizer())))
    assert x.tolist() == [[BOS, 1, 2]] and y.tolist() == [[1, 2, 3]]


def test_array_records_text_is_tokenized_and_repeats(tmp_path):
    write_records(tmp_path / "a.array_record", [{"text": "abc"}])
    it = iter(get_array_record_dataset(str(tmp_path), 3, 1, tokenizer=FakeTokenizer()))
    batches = [np.concatenate([x[0], y[0, -1:]]).tolist() for x, y in (next(it) for _ in range(3))]
    assert batches == [[BOS, ord("a"), ord("b"), ord("c")]] * 3
