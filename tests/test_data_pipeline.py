import importlib
import pickle

import grain
import jax
import jax.numpy as jnp
import numpy as np
from array_record.python.array_record_module import ArrayRecordWriter
from jax.sharding import AxisType
from sws import Config

from data import builders
from data.array_records import get_array_record_dataset
from data.grain_transforms import Tokenize, pack_and_batch
from modelling.layers.attention import make_attention_mask
from parallel import set_sharding_strategy
from runner import make_train_step, resolve_loss_fn


class FakeTokenizer:
    def __init__(self, bos_token_id=99, eos_token_id=98):
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.calls = []

    def encode(self, text, add_special_tokens=True):
        self.calls.append((text, add_special_tokens))
        return [ord(c) % 50 + 1 for c in text]


def test_tokenize_uses_no_special_tokens_and_eos_fallback():
    tok = FakeTokenizer(bos_token_id=None, eos_token_id=42)
    out = Tokenize(tok).map({"text": "abc"})
    assert tok.calls == [("abc", False)]
    assert out["tokens"][0] == 42
    assert out["tokens"].dtype == np.int32


def test_pack_and_batch_plain_and_document_packing():
    tok = FakeTokenizer(bos_token_id=99)
    raw = grain.MapDataset.source([{"text": "abc"}, {"text": "defg"}, {"text": "hij"}])

    ds_plain = pack_and_batch(raw, sequence_length=4, batch_size=2, tokenizer=tok, pack_documents=False)
    x, y = next(iter(ds_plain))
    assert x.shape == (2, 4)
    assert y.shape == (2, 4)
    assert np.array_equal(x[:, 1:], y[:, :-1])

    ds_packed = pack_and_batch(raw, sequence_length=4, batch_size=2, tokenizer=tok, pack_documents=True)
    x_p, y_p, seg_p = next(iter(ds_packed))
    assert x_p.shape == (2, 4)
    assert y_p.shape == (2, 4)
    assert seg_p.shape == (2, 4)
    assert int(seg_p.min()) >= 1
    assert np.array_equal(x_p, x)


def test_make_attention_mask_supports_bool_and_segment_ids():
    bool_mask = jnp.array([[True, True, False]])
    m_bool = make_attention_mask(bool_mask)
    assert m_bool.shape == (1, 1, 3, 3)
    assert bool(m_bool[0, 0, 0, 1]) is True
    assert bool(m_bool[0, 0, 0, 2]) is False

    seg_ids = jnp.array([[1, 1, 2, 2]])
    m_seg = make_attention_mask(seg_ids)
    assert m_seg.shape == (1, 1, 4, 4)
    assert bool(m_seg[0, 0, 1, 0]) is True
    assert bool(m_seg[0, 0, 2, 1]) is False
    assert bool(m_seg[0, 0, 3, 2]) is True


def test_document_packing_train_step_smoke():
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))
    set_sharding_strategy("dp")
    cfg = importlib.import_module("experiments.nanochat.config_debug").get_config().finalize(
        ["parallel.data=1", "model.max_seq_len=8", "data.source=dummy", "data.batch_size=2", "data.pack_documents=True"]
    )
    from experiment import load_experiment, validate_optimizer_result

    spec = load_experiment(cfg)
    weights = spec.init_model_weights(cfg.model, jax.random.PRNGKey(0))
    forward_fn = spec.make_model_forward(cfg.model, tokenizer=None)
    tx, _ = validate_optimizer_result(spec.make_optimizer(cfg), spec.name)
    opt_state = tx.init(weights)
    loss_fn = resolve_loss_fn(spec, forward_fn, cfg)
    train_step, input_sharding = make_train_step(tx, weights, opt_state, loss_fn, pack_documents=True)

    ds = builders.build_dataset(cfg, split="train", tokenizer=None)
    raw_batch = next(iter(ds))
    assert len(raw_batch) == 3
    batch = jax.tree.map(lambda a: jax.make_array_from_process_local_data(input_sharding, a), raw_batch)
    _, _, loss, grad_norm = train_step(weights, opt_state, batch)
    assert bool(jnp.isfinite(loss))
    assert bool(jnp.isfinite(grad_norm))


def test_array_records_sorted_multihost_and_pretokenized(tmp_path, monkeypatch):
    # Write 3 shards with distinct token payloads.
    for shard_idx in (2, 0, 1):
        w = ArrayRecordWriter(str(tmp_path / f"shard_{shard_idx}.array_record"), "group_size:1")
        for r in range(2):
            toks = np.full((6,), shard_idx * 10 + r + 1, dtype=np.int32)
            w.write(pickle.dumps({"tokens": toks}))
        w.close()

    # Passing a tokenizer with pretokenized=True must not crash looking for "text".
    tok = FakeTokenizer()
    host_batches = []
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    for host in (0, 1):
        monkeypatch.setattr(jax, "process_index", lambda h=host: h)
        ds = get_array_record_dataset(
            str(tmp_path), sequence_length=5, batch_size=2, tokenizer=tok, pretokenized=True
        )
        host_batches.append(next(iter(ds))[0])

    assert not np.array_equal(host_batches[0], host_batches[1])


def test_build_dataset_dispatch_and_val_check(monkeypatch):
    cfg = Config()
    cfg.model.vocab_size = 64
    cfg.data.source = "hf"
    cfg.data.hf_name = ["org/ds", "default"]
    cfg.data.tokenizer_name = "gpt2"
    cfg.data.max_length = 16
    cfg.data.batch_size = 2
    cfg.data.val_data_files = ["shard_01822.parquet"]
    cfg = cfg.finalize()

    assert builders.has_validation_data(cfg) is True

    captured = {}

    def fake_get_hf(**kwargs):
        captured.update(kwargs)
        return "hf_ds"

    monkeypatch.setattr(builders, "get_hf_dataset", fake_get_hf)
    tok = FakeTokenizer()
    res = builders.build_dataset(cfg, split="val", tokenizer=tok)
    assert res == "hf_ds"
    assert captured["tokenizer"] is tok
    assert captured["data_files"] == ["shard_01822.parquet"]
