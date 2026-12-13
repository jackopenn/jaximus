import jax.numpy as jnp
import numpy as np

import eval as core_eval


def test_evaluate_batch_keeps_examples_with_empty_choice_span():
    # choice 0 has an empty span (si == ei); choice 1 has the lower loss on its span
    batch = {
        "tokens": [[1, 2, 3], [1, 2, 3, 4]],
        "start_idxs": [3, 3],
        "end_idxs": [3, 4],
        "gold_labels": [1],
        "num_choices": [2],
        "task_type": "multiple_choice",
    }

    def eval_step_fn(input_ids):
        return jnp.ones(input_ids.shape), jnp.zeros(input_ids.shape, dtype=jnp.int32)

    results = core_eval.evaluate_batch(batch, eval_step_fn, pad_token_id=0, max_seq_len=8, eval_batch_size=4)

    assert [bool(r) for r in results] == [True]


def test_core_metric_averages_all_tasks_including_language_modeling(tmp_path, monkeypatch):
    tasks = [{"label": "mc", "icl_task_type": "multiple_choice"}, {"label": "lm", "icl_task_type": "language_modeling"}]
    scores = {"mc": 0.75, "lm": 0.4}
    monkeypatch.setattr(core_eval, "download_eval_bundle", lambda path: tmp_path)
    monkeypatch.setattr(core_eval, "make_eval_step", lambda forward_fn, weights: None)
    monkeypatch.setattr(core_eval, "load_core_config", lambda path: tasks)
    monkeypatch.setattr(core_eval, "load_random_baselines", lambda path: {"mc": 0.5, "lm": 0.0})
    monkeypatch.setattr(core_eval, "evaluate_task", lambda task, *args: scores[task["label"]])

    out = core_eval.evaluate_model(None, None, None, None, tmp_path)

    assert np.isclose(out["centered_results"]["mc"], 0.5)
    assert np.isclose(out["centered_results"]["lm"], 0.4)
    assert np.isclose(out["core_metric"], 0.45)
