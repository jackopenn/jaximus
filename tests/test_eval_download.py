import zipfile

import core_eval


def test_download_eval_bundle_downloads_when_missing_on_any_host(tmp_path, monkeypatch):
    calls = []

    def fake_urlretrieve(url, filename):
        calls.append((url, filename))
        with zipfile.ZipFile(filename, "w") as zf:
            zf.writestr("eval_bundle/core.yaml", "icl_tasks: []\n")
            zf.writestr("eval_bundle/eval_meta_data.csv", "Eval Task,Random baseline\n")

    sync_calls = []
    monkeypatch.setattr(core_eval.jax, "process_index", lambda: 1)
    monkeypatch.setattr(core_eval.jax, "process_count", lambda: 2)
    monkeypatch.setattr(core_eval.multihost_utils, "sync_global_devices", lambda name: sync_calls.append(name))
    monkeypatch.setattr(core_eval.urllib.request, "urlretrieve", fake_urlretrieve)

    bundle_path = core_eval.download_eval_bundle(tmp_path)

    assert bundle_path.exists()
    assert len(calls) == 1
    assert sync_calls == ["eval_bundle_download"]


def test_download_eval_bundle_skips_download_when_cached(tmp_path, monkeypatch):
    (tmp_path / "eval_bundle").mkdir()
    sync_calls = []

    monkeypatch.setattr(core_eval.jax, "process_index", lambda: 1)
    monkeypatch.setattr(core_eval.jax, "process_count", lambda: 2)
    monkeypatch.setattr(core_eval.multihost_utils, "sync_global_devices", lambda name: sync_calls.append(name))
    monkeypatch.setattr(
        core_eval.urllib.request,
        "urlretrieve",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("downloaded despite existing cache")),
    )

    bundle_path = core_eval.download_eval_bundle(tmp_path)

    assert bundle_path.exists()
    assert sync_calls == ["eval_bundle_download"]
