import zipfile

import eval as core_eval


def fake_urlretrieve(calls):
    def _urlretrieve(url, filename):
        calls.append((url, filename))
        with zipfile.ZipFile(filename, "w") as zf:
            zf.writestr("eval_bundle/core.yaml", "icl_tasks: []\n")
            zf.writestr("eval_bundle/eval_meta_data.csv", "Eval Task,Random baseline\n")

    return _urlretrieve


def test_download_eval_bundle_downloads_when_missing(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(core_eval.jax, "process_count", lambda: 1)
    monkeypatch.setattr(core_eval.urllib.request, "urlretrieve", fake_urlretrieve(calls))

    bundle_path = core_eval.download_eval_bundle(tmp_path)

    assert (bundle_path / "core.yaml").exists()
    assert len(calls) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["eval_bundle"]


def test_download_eval_bundle_nonzero_process_downloads_on_own_disk(tmp_path, monkeypatch):
    calls, sync_calls = [], []
    monkeypatch.setattr(core_eval.jax, "process_index", lambda: 1)
    monkeypatch.setattr(core_eval.jax, "process_count", lambda: 2)
    monkeypatch.setattr(core_eval.jax.experimental.multihost_utils, "sync_global_devices", sync_calls.append)
    monkeypatch.setattr(core_eval.urllib.request, "urlretrieve", fake_urlretrieve(calls))

    bundle_path = core_eval.download_eval_bundle(tmp_path)

    assert (bundle_path / "core.yaml").exists()
    assert len(calls) == 1
    assert sync_calls == ["eval_bundle_download"]


def test_download_eval_bundle_skips_when_cached(tmp_path, monkeypatch):
    (tmp_path / "eval_bundle").mkdir()
    calls = []
    monkeypatch.setattr(core_eval.jax, "process_count", lambda: 1)
    monkeypatch.setattr(core_eval.urllib.request, "urlretrieve", fake_urlretrieve(calls))

    core_eval.download_eval_bundle(tmp_path)

    assert calls == []


def test_download_eval_bundle_tolerates_concurrent_download(tmp_path, monkeypatch):
    calls = []

    def racing_urlretrieve(url, filename):
        fake_urlretrieve(calls)(url, filename)
        (tmp_path / "eval_bundle").mkdir()
        (tmp_path / "eval_bundle" / "core.yaml").write_text("icl_tasks: []\n")

    monkeypatch.setattr(core_eval.jax, "process_count", lambda: 1)
    monkeypatch.setattr(core_eval.urllib.request, "urlretrieve", racing_urlretrieve)

    bundle_path = core_eval.download_eval_bundle(tmp_path)

    assert (bundle_path / "core.yaml").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["eval_bundle"]
