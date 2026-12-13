import json
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import pytest
from jax.sharding import AxisType

import core_eval
from generate import generate
from parallel import set_sharding_strategy


@pytest.fixture(scope="module", autouse=True)
def _mesh():
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))
    set_sharding_strategy("dp")


class SimpleTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token = None

    def encode(self, text, add_special_tokens=False):
        return [3 + (ord(c) % 10) for c in text]

    def decode(self, token_ids, skip_special_tokens=False):
        return " ".join(str(int(t)) for t in token_ids)


def test_eval_and_generate_reuse_jit_cache():
    vocab = 16
    trace_count_eval = 0
    trace_count_gen = 0

    def fake_eval_forward(tokens, weights):
        nonlocal trace_count_eval
        trace_count_eval += 1
        return jnp.zeros((*tokens.shape, vocab), dtype=jnp.float32) + weights["bias"]

    def fake_gen_forward(tokens, weights):
        nonlocal trace_count_gen
        trace_count_gen += 1
        return jnp.zeros((*tokens.shape, vocab), dtype=jnp.float32) + weights["bias"]

    weights = {"bias": jnp.zeros((vocab,), dtype=jnp.float32)}
    tok = SimpleTokenizer()

    for _ in range(3):
        step_fn = core_eval.make_eval_step(fake_eval_forward, weights)
        core_eval.forward_model(step_fn, jnp.ones((2, 4), dtype=jnp.int32), max_seq_len=8, eval_batch_size=4)
    assert trace_count_eval == 1

    for _ in range(3):
        generate(weights, None, tok, fake_gen_forward, prompts=["ab", "cdef"], max_length=10, n_samples=1, top_k=4)
    assert trace_count_gen == 1
    assert tok.pad_token is None


def test_generate_right_padding_is_invariant_to_longer_prompts():
    vocab = 16
    weights = {"w": jnp.zeros((1,), dtype=jnp.float32)}
    tok = SimpleTokenizer()

    def pos_dependent_forward(tokens, _weights):
        # Logits depend explicitly on both token value and its sequence position.
        B, S = tokens.shape
        pos = jnp.arange(S, dtype=jnp.int32)[None, :]
        target = (tokens + pos + 1) % vocab
        return jax.nn.one_hot(target, vocab, dtype=jnp.float32) * 10.0

    solo = generate(
        weights, None, tok, pos_dependent_forward, prompts=["ab"], max_length=12, n_samples=1, top_k=1, temperature=0.0
    )
    batched = generate(
        weights,
        None,
        tok,
        pos_dependent_forward,
        prompts=["ab", "abcdefg"],
        max_length=12,
        n_samples=1,
        top_k=1,
        temperature=0.0,
    )
    # Solo prompt gets longer gen_len, so compare the common generated prefix.
    solo_toks = solo["ab"][0].split()
    batched_toks = batched["ab"][0].split()
    assert solo_toks[: len(batched_toks)] == batched_toks


def test_core_metric_includes_lm_tasks_and_keeps_empty_span(tmp_path):
    bundle = tmp_path / "eval_bundle"
    (bundle / "eval_data").mkdir(parents=True)
    (bundle / "core.yaml").write_text(
        """
icl_tasks:
  - label: mc_task
    dataset_uri: mc.jsonl
    icl_task_type: multiple_choice
    num_fewshot: [0]
    continuation_delimiter: " "
  - label: lm_pass
    dataset_uri: lm_pass.jsonl
    icl_task_type: language_modeling
    num_fewshot: [0]
    continuation_delimiter: ""
  - label: lm_fail
    dataset_uri: lm_fail.jsonl
    icl_task_type: language_modeling
    num_fewshot: [0]
    continuation_delimiter: ""
""".strip()
    )
    (bundle / "eval_meta_data.csv").write_text("Eval Task,Random baseline\nmc_task,50\nlm_pass,0\nlm_fail,0\n")
    # Choice 0 ("a") is a prefix of choice 1 ("ab") -> empty continuation span on choice 0.
    (bundle / "eval_data" / "mc.jsonl").write_text(
        json.dumps({"query": "q", "choices": ["a", "ab"], "gold": 1}) + "\n"
    )
    (bundle / "eval_data" / "lm_pass.jsonl").write_text(json.dumps({"context": "hi", "continuation": "x"}) + "\n")
    (bundle / "eval_data" / "lm_fail.jsonl").write_text(json.dumps({"context": "hi", "continuation": "y"}) + "\n")

    vocab = 16
    tok = SimpleTokenizer()
    target_tok = tok.encode("x")[0]

    def fake_forward(tokens, _weights):
        return jax.nn.one_hot(jnp.full(tokens.shape, target_tok, dtype=jnp.int32), vocab) * 5.0

    class DummyCfg:
        max_seq_len = 16

    out = core_eval.evaluate_model(
        {"w": jnp.zeros((1,))}, DummyCfg(), fake_forward, tok, str(tmp_path), max_per_task=-1, eval_batch_size=4
    )
    assert out["results"]["mc_task"] == 1.0
    assert out["results"]["lm_pass"] == 1.0
    assert out["results"]["lm_fail"] == 0.0
    # Average over all 3 tasks (including both LM tasks): (1 + 1 + 0) / 3.
    assert abs(out["core_metric"] - (2.0 / 3.0)) < 1e-6


def test_eval_and_generate_work_under_2device_fsdp():
    script = """
import importlib
import jax
import jax.numpy as jnp
from jax.sharding import AxisType
import core_eval
from experiment import load_experiment
from generate import generate
from parallel import set_sharding_strategy

jax.set_mesh(jax.make_mesh((2,), ("data",), (AxisType.Explicit,)))
set_sharding_strategy("fsdp")
cfg = importlib.import_module("experiments.nanochat.config_debug").get_config().finalize(
    ["parallel.data=2", "parallel.strategy=fsdp", "model.num_layers=2", "model.max_seq_len=16", "model.vocab_size=64"]
)
spec = load_experiment(cfg)
weights = spec.init_model_weights(cfg.model, jax.random.PRNGKey(0))
forward_fn = spec.make_model_forward(cfg.model, tokenizer=None)

step_fn = core_eval.make_eval_step(forward_fn, weights)
losses, preds = core_eval.forward_model(step_fn, jnp.ones((3, 8), dtype=jnp.int32), max_seq_len=16, eval_batch_size=4)
assert losses.shape == (3, 8)
assert preds.shape == (3, 8)

class Tok:
    bos_token_id = 1
    eos_token_id = 2
    def encode(self, s, add_special_tokens=False):
        return [2, 3][:max(1, len(s) % 3)]
    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(int(x)) for x in ids)

samples = generate(weights, cfg.model, Tok(), forward_fn, prompts=["a", "abcd"], max_length=10, n_samples=2, top_k=4)
assert len(samples) == 2
assert all(len(v) == 2 for v in samples.values())
"""
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
