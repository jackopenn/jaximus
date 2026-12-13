import importlib

import pytest

import train


def _run(monkeypatch, tmp_path, overrides):
    val_steps = []

    class RecordingWandb(train.DummyWandb):
        def log(self, metrics, step=None):
            if "val/loss" in metrics:
                val_steps.append(step)

    monkeypatch.setattr(train, "DummyWandb", RecordingWandb)
    base = ["parallel.data=1", "model.max_seq_len=16", "data.source=dummy", f"checkpoint_dir={tmp_path}"]
    train.train(importlib.import_module("experiments.nanochat.config_debug").get_config().finalize(base + overrides))
    return val_steps


def test_val_runs_in_loop_and_once_at_end(monkeypatch, tmp_path):
    assert _run(monkeypatch, tmp_path, ["max_steps=3", "val_every=2", "val_batches=1"]) == [2, 3]


def test_val_enabled_without_batches_fails_at_startup(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="val_batches"):
        _run(monkeypatch, tmp_path, ["max_steps=3", "val_every=2", "val_batches=0"])
