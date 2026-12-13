from types import SimpleNamespace

import grain
import jax
import numpy as np
import pytest
from test_data_tokenization import BOS, FakeTokenizer, write_records

from data import builders
from data.array_records import get_array_record_dataset
from data.grain_transforms import pack_and_batch

DOCS = ["abc", "de", "fghij", "k"]


def test_pack_and_batch_bos_shift_and_lengths():
    S, B = 4, 2
    ds = grain.MapDataset.source([{"text": t} for t in DOCS]).to_iter_dataset()
    batches = list(pack_and_batch(ds, S, B, FakeTokenizer()))
    stream = sum([[BOS] + [ord(c) for c in t] for t in DOCS], [])
    chunks = [stream[i : i + S + 1] for i in range(0, len(stream), S + 1)]
    assert len(batches) == len(chunks) // B
    for b, (x, y) in enumerate(batches):
        assert x.shape == y.shape == (B, S)
        np.testing.assert_array_equal(x[:, 1:], y[:, :-1])
        for i in range(B):
            assert np.concatenate([x[i], y[i, -1:]]).tolist() == chunks[b * B + i]


def test_array_records_hosts_are_disjoint_and_cover_all(tmp_path, monkeypatch):
    for name in ["c", "a", "b"]:
        write_records(tmp_path / f"{name}.array_record", [{"tokens": [BOS, ord(name) * 10 + i]} for i in range(2)])
    pc = 2
    monkeypatch.setattr(jax, "process_count", lambda: pc)
    seen = []
    for pi in range(pc):
        monkeypatch.setattr(jax, "process_index", lambda pi=pi: pi)
        it = iter(get_array_record_dataset(str(tmp_path), 1, pc))
        seen.append({int(next(it)[1][0, 0]) for _ in range(3)})
    assert seen[0].isdisjoint(seen[1])
    assert seen[0] | seen[1] == {ord(n) * 10 + i for n in "abc" for i in range(2)}


def make_cfg(**data):
    return SimpleNamespace(data=SimpleNamespace(**data), model=SimpleNamespace(vocab_size=50))


def test_build_dataset_dummy():
    x, y = next(iter(builders.build_dataset(make_cfg(source="dummy", max_length=8, batch_size=2))))
    assert x.shape == y.shape == (2, 8)


def test_build_dataset_array_records_with_tokenizer(tmp_path):
    write_records(tmp_path / "a.array_record", [{"tokens": [BOS, 1, 2, 3, 4]}])
    cfg = make_cfg(source="array_records", path=str(tmp_path), max_length=4, batch_size=1)
    x, y = next(iter(builders.build_dataset(cfg, tokenizer=FakeTokenizer())))
    assert x.tolist() == [[BOS, 1, 2, 3]] and y.tolist() == [[1, 2, 3, 4]]


def test_build_dataset_hf_passes_tokenizer_and_val_split(monkeypatch):
    calls = []
    monkeypatch.setattr(builders, "get_hf_dataset", lambda **kw: calls.append(kw))
    tok = FakeTokenizer()
    cfg = make_cfg(hf_name=["x"], max_length=8, batch_size=2, val_split="validation")
    builders.build_dataset(cfg, split="val", tokenizer=tok)
    assert calls[0]["tokenizer"] is tok and calls[0]["split"] == "validation" and calls[0]["sequence_length"] == 8


def test_build_dataset_errors():
    with pytest.raises(ValueError):
        builders.build_dataset(make_cfg(source="array_records"))
    with pytest.raises(ValueError):
        builders.build_dataset(make_cfg(source="nope"))
