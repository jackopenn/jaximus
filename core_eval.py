"""
Functions for evaluating the CORE metric, as described in the DCLM paper.
https://arxiv.org/abs/2406.11794
"""

import csv
import json
import random
import urllib.request
import zipfile
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml
from jax.experimental import multihost_utils
from jax.sharding import reshard
from jinja2 import Template
from tqdm import tqdm

from parallel import l2p

EVAL_BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"


def download_eval_bundle(eval_data_path):
    """Download and extract eval bundle on any host that does not already have it cached."""
    cache_dir = Path(eval_data_path)
    bundle_path = cache_dir / "eval_bundle"

    if not bundle_path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        zip_path = cache_dir / f"eval_bundle_{jax.process_index()}.zip"

        if jax.process_index() == 0:
            print(f"Downloading eval bundle from {EVAL_BUNDLE_URL}...")
        urllib.request.urlretrieve(EVAL_BUNDLE_URL, zip_path)

        if jax.process_index() == 0:
            print("Extracting eval bundle...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(cache_dir)

        zip_path.unlink(missing_ok=True)

    if jax.process_count() > 1:
        multihost_utils.sync_global_devices("eval_bundle_download")

    return bundle_path


def load_core_config(bundle_path):
    """Load core.yaml task configurations."""
    with open(bundle_path / "core.yaml") as f:
        return yaml.safe_load(f)["icl_tasks"]


def load_task_data(bundle_path, dataset_uri):
    """Load task data from jsonl file."""
    data_path = bundle_path / "eval_data" / dataset_uri
    with open(data_path) as f:
        return [json.loads(line) for line in f]


def load_random_baselines(bundle_path):
    """Load random baselines from eval_meta_data.csv."""
    baselines = {}
    with open(bundle_path / "eval_meta_data.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            task_name = row["Eval Task"]
            baseline_pct = float(row["Random baseline"]) if row["Random baseline"] else 0.0
            baselines[task_name] = baseline_pct / 100.0
    return baselines


MC_TEMPLATE = Template(
    """
{%- for example in fewshot_examples -%}
{{ example.query }}{{ continuation_delimiter }}{{ example.choices[example.gold] }}

{% endfor -%}
{{ item.query }}{{ continuation_delimiter }}{{ choice }}""".strip()
)


SCHEMA_TEMPLATE = Template(
    """
{%- for example in fewshot_examples -%}
{{ example.context_options[example.gold] }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ context }}{{ continuation_delimiter }}{{ item.continuation }}""".strip()
)


LM_TEMPLATE = Template(
    """
{%- for example in fewshot_examples -%}
{{ example.context | trim }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ item.context | trim }}{{ continuation_delimiter }}{% if include_continuation %}{{ item.continuation }}{% endif %}""".strip()
)


def render_prompts_mc(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a multiple choice question."""
    fewshot_examples = fewshot_examples or []
    context = {"fewshot_examples": fewshot_examples, "continuation_delimiter": continuation_delimiter, "item": item}
    return [MC_TEMPLATE.render(choice=choice, **context) for choice in item["choices"]]


def render_prompts_schema(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a schema question."""
    fewshot_examples = fewshot_examples or []
    context = {"fewshot_examples": fewshot_examples, "continuation_delimiter": continuation_delimiter, "item": item}
    return [SCHEMA_TEMPLATE.render(context=ctx, **context) for ctx in item["context_options"]]


def render_prompts_lm(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a language modeling task."""
    fewshot_examples = fewshot_examples or []
    context = {"fewshot_examples": fewshot_examples, "continuation_delimiter": continuation_delimiter, "item": item}
    prompt_without = LM_TEMPLATE.render(include_continuation=False, **context).strip()
    prompt_with = LM_TEMPLATE.render(include_continuation=True, **context)
    return [prompt_without, prompt_with]


def find_common_length(token_sequences, direction="left"):
    """Find the length of the common prefix or suffix across token sequences."""
    min_len = min(len(seq) for seq in token_sequences)
    indices = {"left": range(min_len), "right": range(-1, -min_len - 1, -1)}[direction]
    for i, idx in enumerate(indices):
        token = token_sequences[0][idx]
        if not all(seq[idx] == token for seq in token_sequences):
            return i
    return min_len


def stack_sequences(tokens, pad_token_id):
    """Stack up a list of token sequences, pad to longest on the right."""
    bsz, seq_len = len(tokens), max(len(x) for x in tokens)
    input_ids = np.full((bsz, seq_len), pad_token_id, dtype=np.int32)
    for i, x in enumerate(tokens):
        input_ids[i, : len(x)] = x
    return input_ids


def batch_sequences_mc(tokenizer, prompts, bos_token_id):
    """Batch sequences for multiple choice (common prefix)."""
    tokens = [[bos_token_id] + tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    answer_start_idx = find_common_length(tokens, direction="left")
    start_indices = [answer_start_idx] * len(prompts)
    end_indices = [len(x) for x in tokens]
    return tokens, start_indices, end_indices


def batch_sequences_schema(tokenizer, prompts, bos_token_id):
    """Batch sequences for schema tasks (common suffix)."""
    tokens = [[bos_token_id] + tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    suffix_length = find_common_length(tokens, direction="right")
    end_indices = [len(x) for x in tokens]
    start_indices = [ei - suffix_length for ei in end_indices]
    return tokens, start_indices, end_indices


def batch_sequences_lm(tokenizer, prompts, bos_token_id):
    """Batch sequences for LM tasks (prompt without/with continuation)."""
    tokens = [[bos_token_id] + tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    tokens_without, tokens_with = tokens
    start_idx, end_idx = len(tokens_without), len(tokens_with)
    return [tokens_with], [start_idx], [end_idx]


def get_fewshot_examples(data, idx, num_fewshot):
    """Get fewshot examples for a given data index."""
    if num_fewshot <= 0:
        return []
    rng = random.Random(1234 + idx)
    available_indices = [i for i in range(len(data)) if i != idx]
    fewshot_indices = rng.sample(available_indices, min(num_fewshot, len(available_indices)))
    return [data[i] for i in fewshot_indices]


def crop_sequences(tokens, start_idxs, end_idxs, max_seq_len):
    """Crop sequences to max_seq_len from the left, adjusting indices accordingly."""
    if max_seq_len is None:
        return tokens, start_idxs, end_idxs
    new_tokens, new_start_idxs, new_end_idxs = [], [], []
    for t, s, e in zip(tokens, start_idxs, end_idxs):
        if len(t) > max_seq_len:
            num_to_crop = len(t) - max_seq_len
            new_tokens.append(t[-max_seq_len:])
            new_start_idxs.append(max(1, s - num_to_crop))
            new_end_idxs.append(e - num_to_crop)
        else:
            new_tokens.append(t)
            new_start_idxs.append(s)
            new_end_idxs.append(e)
    return new_tokens, new_start_idxs, new_end_idxs


def prepare_batch(data, indices, tokenizer, task_meta, bos_token_id, max_seq_len):
    """Prepare a batch of examples for evaluation."""
    all_tokens = []
    example_ids = []
    start_idxs = []
    end_idxs = []
    gold_labels = []
    num_choices_list = []

    task_type = task_meta["task_type"]
    continuation_delimiter = task_meta["continuation_delimiter"]
    num_fewshot = task_meta["num_fewshot"]

    for batch_idx, data_idx in enumerate(indices):
        item = data[data_idx]
        fewshot_examples = get_fewshot_examples(data, data_idx, num_fewshot)

        if task_type == "multiple_choice":
            prompts = render_prompts_mc(item, continuation_delimiter, fewshot_examples)
            tokens, starts, ends = batch_sequences_mc(tokenizer, prompts, bos_token_id)
        elif task_type == "schema":
            prompts = render_prompts_schema(item, continuation_delimiter, fewshot_examples)
            tokens, starts, ends = batch_sequences_schema(tokenizer, prompts, bos_token_id)
        else:  # language_modeling
            prompts = render_prompts_lm(item, continuation_delimiter, fewshot_examples)
            tokens, starts, ends = batch_sequences_lm(tokenizer, prompts, bos_token_id)

        tokens, starts, ends = crop_sequences(tokens, starts, ends, max_seq_len)

        num_choices = len(tokens)
        for choice_idx in range(num_choices):
            all_tokens.append(tokens[choice_idx])
            example_ids.append(batch_idx)
            start_idxs.append(starts[choice_idx])
            end_idxs.append(ends[choice_idx])

        gold_labels.append(item.get("gold", 0))
        num_choices_list.append(num_choices)

    return {
        "tokens": all_tokens,
        "example_ids": example_ids,
        "start_idxs": start_idxs,
        "end_idxs": end_idxs,
        "gold_labels": gold_labels,
        "num_choices": num_choices_list,
        "task_type": task_type,
    }


def evaluate_batch(batch, eval_step_fn, pad_token_id, max_seq_len, eval_batch_size):
    """Evaluate a batch and return list of is_correct per example."""
    tokens = batch["tokens"]
    start_idxs = batch["start_idxs"]
    end_idxs = batch["end_idxs"]
    gold_labels = batch["gold_labels"]
    num_choices = batch["num_choices"]
    task_type = batch["task_type"]

    if not tokens:
        return []

    input_ids_np = stack_sequences(tokens, pad_token_id)
    losses_np, predictions_np = forward_model(
        eval_step_fn, input_ids_np, max_seq_len, eval_batch_size, pad_token_id=pad_token_id
    )

    results = []
    row_offset = 0

    for ex_idx, n_choices in enumerate(num_choices):
        if task_type == "language_modeling":
            si, ei = start_idxs[row_offset], end_idxs[row_offset]
            pred_tokens = predictions_np[row_offset, si - 1 : ei - 1]
            actual_tokens = input_ids_np[row_offset, si:ei]
            is_correct = bool(np.all(pred_tokens == actual_tokens))
        else:
            # Empty continuation span occurs when one choice is a token-prefix of another; score as +inf.
            choice_losses = [
                float(losses_np[r, start_idxs[r] - 1 : end_idxs[r] - 1].mean()) if start_idxs[r] < end_idxs[r] else np.inf
                for r in range(row_offset, row_offset + n_choices)
            ]
            pred_idx = choice_losses.index(min(choice_losses))
            is_correct = pred_idx == gold_labels[ex_idx]

        results.append(is_correct)
        row_offset += n_choices

    return results


@partial(jax.jit, static_argnums=(0,))
def _eval_step(forward_fn, input_ids, weights):
    logits = forward_fn(input_ids, weights)
    target_ids = jnp.roll(input_ids, -1, axis=-1)
    losses = optax.softmax_cross_entropy_with_integer_labels(logits, target_ids)
    predictions = jnp.argmax(logits, axis=-1)
    losses = reshard(losses, l2p(("batch", "seq")))
    predictions = reshard(predictions, l2p(("batch", "seq")))
    return losses, predictions


def make_eval_step(forward_fn, weights):
    """Return callable eval step reusing module-level JIT cache keyed by forward_fn."""
    return lambda input_ids: _eval_step(forward_fn, input_ids, weights)


def forward_model(eval_step_fn, input_ids, max_seq_len, eval_batch_size, pad_token_id=0):
    """Run JIT-compiled eval step with fixed-shape padding sharded across data devices."""
    input_ids_np = np.asarray(input_ids, dtype=np.int32)
    batch_size, seq_len = input_ids_np.shape
    if batch_size > eval_batch_size:
        raise ValueError(f"Eval batch has {batch_size} rows, exceeding eval_batch_size={eval_batch_size}")

    n_devices = jax.device_count()
    padded_batch_size = ((eval_batch_size + n_devices - 1) // n_devices) * n_devices
    batch_pad = padded_batch_size - batch_size
    seq_pad = max_seq_len - seq_len
    if batch_pad > 0 or seq_pad > 0:
        input_ids_np = np.pad(input_ids_np, [(0, batch_pad), (0, seq_pad)], constant_values=pad_token_id)

    local_bs = padded_batch_size // jax.process_count()
    start = jax.process_index() * local_bs
    local_ids = input_ids_np[start : start + local_bs]
    sharded_ids = jax.make_array_from_process_local_data(l2p(("batch", "seq")), local_ids)

    losses, predictions = eval_step_fn(sharded_ids)
    all_losses, all_preds = multihost_utils.process_allgather((losses, predictions), tiled=True)
    return np.asarray(all_losses)[:batch_size, :seq_len], np.asarray(all_preds)[:batch_size, :seq_len]


def _resolve_bos_token_id(tokenizer) -> int:
    if tokenizer.bos_token_id is not None:
        return int(tokenizer.bos_token_id)
    if tokenizer.eos_token_id is not None:
        return int(tokenizer.eos_token_id)
    return 0


def evaluate_task(task_config, bundle_path, tokenizer, eval_step_fn, max_seq_len, max_per_task=-1, eval_batch_size=256):
    """Evaluate all examples for a single task with batching."""
    dataset_uri = task_config["dataset_uri"]
    task_type = task_config["icl_task_type"]
    num_fewshot = task_config["num_fewshot"][0]
    continuation_delimiter = task_config.get("continuation_delimiter", "")
    label = task_config["label"]

    data = load_task_data(bundle_path, dataset_uri)
    if max_per_task > 0:
        data = data[:max_per_task]

    task_meta = {"task_type": task_type, "num_fewshot": num_fewshot, "continuation_delimiter": continuation_delimiter}
    main_process = jax.process_index() == 0
    bos_token_id = _resolve_bos_token_id(tokenizer)
    pad_token_id = bos_token_id

    correct = []
    pending_indices = []
    pending_rows = 0
    iterator = tqdm(range(len(data)), desc=label, disable=not main_process, leave=False)

    for idx in iterator:
        item = data[idx]
        if task_type == "multiple_choice":
            num_choices = len(item["choices"])
        elif task_type == "schema":
            num_choices = len(item["context_options"])
        else:  # language_modeling
            num_choices = 1

        if num_choices > eval_batch_size:
            raise ValueError(
                f"Task {label!r} example {idx} has {num_choices} choices, exceeding eval_batch_size={eval_batch_size}"
            )

        if pending_rows + num_choices > eval_batch_size and pending_rows > 0:
            batch = prepare_batch(data, pending_indices, tokenizer, task_meta, bos_token_id, max_seq_len)
            results = evaluate_batch(batch, eval_step_fn, pad_token_id, max_seq_len, eval_batch_size)
            correct.extend([float(r) for r in results])
            pending_indices = []
            pending_rows = 0
            if main_process:
                iterator.set_postfix(acc=f"{sum(correct) / len(correct):.2%}")

        pending_indices.append(idx)
        pending_rows += num_choices

    if pending_indices:
        batch = prepare_batch(data, pending_indices, tokenizer, task_meta, bos_token_id, max_seq_len)
        results = evaluate_batch(batch, eval_step_fn, pad_token_id, max_seq_len, eval_batch_size)
        correct.extend([float(r) for r in results])

    return sum(correct) / len(correct) if correct else 0.0


def evaluate_model(weights, config, forward_fn, tokenizer, eval_data_path, max_per_task=-1, eval_batch_size=256):
    """Evaluate model on CORE benchmark tasks (matching DCLM / nanochat CORE averaging)."""
    bundle_path = download_eval_bundle(eval_data_path)
    main_process = jax.process_index() == 0
    max_seq_len = getattr(config, "max_seq_len", 2048)

    eval_step_fn = make_eval_step(forward_fn, weights)

    task_configs = load_core_config(bundle_path)
    random_baselines = load_random_baselines(bundle_path)

    results = {}
    for task_config in task_configs:
        label = task_config["label"]
        score = evaluate_task(
            task_config, bundle_path, tokenizer, eval_step_fn, max_seq_len, max_per_task, eval_batch_size
        )
        results[label] = score

        if main_process:
            print(f"{label}: {score:.4f}")

    centered_results = {}
    for label, score in results.items():
        baseline = random_baselines.get(label, 0.0)
        centered_results[label] = (score - baseline) / (1.0 - baseline) if baseline < 1.0 else score

    core_metric = sum(centered_results.values()) / len(centered_results) if centered_results else 0.0

    if main_process:
        print(f"\nCORE metric: {core_metric:.4f}")

    return {"results": results, "centered_results": centered_results, "core_metric": core_metric}


if __name__ == "__main__":
    print("Usage: from core_eval import evaluate_model")
    print("       results = evaluate_model(weights, config, model_forward, tokenizer, eval_data_path)")
