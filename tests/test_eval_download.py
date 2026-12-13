import zipfile

import eval as core_eval


def test_download_eval_bundle_only_downloads_on_process_zero(tmp_path, monkeypatch):
    calls = []

    def fake_urlretrieve(url, filename):
        calls.append((url, filename))
        with zipfile.ZipFile(filename, "w") as zf:
            zf.writestr("eval_bundle/core.yaml", "icl_tasks: []\n")
            zf.writestr("eval_bundle/eval_meta_data.csv", "Eval Task,Random baseline\n")

    monkeypatch.setattr(core_eval.jax, "process_index", lambda: 0)
    monkeypatch.setattr(core_eval.jax, "process_count", lambda: 1)
    monkeypatch.setattr(core_eval.urllib.request, "urlretrieve", fake_urlretrieve)

    bundle_path = core_eval.download_eval_bundle(tmp_path)

    assert bundle_path.exists()
    assert len(calls) == 1


def test_download_eval_bundle_nonzero_process_waits_without_download(tmp_path, monkeypatch):
    (tmp_path / "eval_bundle").mkdir()
    sync_calls = []

    monkeypatch.setattr(core_eval.jax, "process_index", lambda: 1)
    monkeypatch.setattr(core_eval.jax, "process_count", lambda: 2)
    monkeypatch.setattr(
        core_eval.jax.experimental.multihost_utils,
        "sync_global_devices",
        lambda name: sync_calls.append(name),
    )
    monkeypatch.setattr(
        core_eval.urllib.request,
        "urlretrieve",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("nonzero process downloaded bundle")),
    )

    bundle_path = core_eval.download_eval_bundle(tmp_path)

    assert bundle_path.exists()
    assert sync_calls == ["eval_bundle_download"]
