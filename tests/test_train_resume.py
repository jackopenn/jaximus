import importlib

import pytest

import train


def _run(monkeypatch, checkpoint_dir, overrides):
    logged = {}

    class RecordingWandb(train.DummyWandb):
        def log(self, metrics, step=None):
            if "loss" in metrics:
                logged[step] = metrics

    monkeypatch.setattr(train, "DummyWandb", RecordingWandb)
    base = [
        "parallel.data=1",
        "model.max_seq_len=16",
        "data.source=dummy",
        "data.batch_size=2",
        "optimizer.accum_steps=2",
        "generate_every=-1",
        "val_every=-1",
        "eval_every=-1",
        f"checkpoint_dir={checkpoint_dir}",
    ]
    train.train(importlib.import_module("experiments.nanochat.config_debug").get_config().finalize(base + overrides))
    return logged


def test_resume_continues_data_and_metrics(monkeypatch, tmp_path):
    ckpt = ["max_steps=4", "checkpoint_every=2", "checkpoint_max_to_keep=2"]
    full = _run(monkeypatch, tmp_path / "full", ckpt)
    resumed = _run(monkeypatch, tmp_path / "resumed", ["max_steps=4", f"resume_from={tmp_path}/full/2"])

    assert sorted(resumed) == [3, 4]
    for step in (3, 4):
        assert resumed[step]["loss"] == pytest.approx(full[step]["loss"], rel=1e-5)
        assert resumed[step]["tokens_consumed"] == full[step]["tokens_consumed"]
        assert resumed[step]["total_flops"] == full[step]["total_flops"]

    assert _run(monkeypatch, tmp_path / "full", ckpt + ["resume_from=latest"]) == {}
