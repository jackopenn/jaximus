# Jaximus

An opinionated, explicit, and functional JAX repo for LLM architecture experiments.

Jaximus keeps architecture code in experiment directories and centralizes repeated training mechanics in the shared runner: dataset construction, scan-based gradient accumulation, logging, checkpointing, resume, profiling, validation, generation, and CORE eval.

## Setup

```bash
git clone <repo> && cd jaximus
uv venv && source .venv/bin/activate
uv pip install -e ".[tpu]"  # or [gpu] or [cpu] (add [notebooks] for analysis notebooks)
```

## Usage

```bash
uv run python train.py --config experiments/nanochat/config.py
```

Useful overrides:

```bash
uv run python train.py --config experiments/nanochat/config_debug.py data.source=dummy max_steps=2
uv run python train.py --config experiments/nanochat/config_debug.py data.source=dummy data.pack_documents=True max_steps=2
uv run python train.py --config experiments/nanochat/config.py resume_from=latest
uv run python train.py --config experiments/nanochat/config.py resume_from=gs://bucket/checkpoints/5000
```

## Experiment Contract

Each experiment is a self-contained directory under `experiments/`:

```text
experiments/
└── my_experiment/
    ├── __init__.py
    ├── config.py        # get_config() -> sws.Config
    ├── config_debug.py  # small local debug config
    ├── model.py         # init_model_weights(), make_model_forward()
    └── optimizer.py     # make_optimizer()
```

The trainer loads experiments through `load_experiment(cfg)` and validates this contract before training starts.

### `config.py`

```python
from sws import Config


def get_config():
    cfg = Config()
    cfg.experiment = "experiments.my_experiment"
    cfg.seed = 42
    cfg.exp_name = "my-experiment"

    cfg.model.vocab_size = 50304
    cfg.model.num_layers = 20
    cfg.model.hidden_dim = lambda: cfg.model.num_layers * 64
    cfg.model.max_seq_len = 2048

    cfg.data.source = "hf"  # "hf", "array_records", or "dummy"
    cfg.data.hf_name = ["HuggingFaceFW/fineweb-edu", "sample-100BT"]
    cfg.data.tokenizer_name = "gpt2"
    cfg.data.max_length = lambda: cfg.model.max_seq_len
    cfg.data.pack_documents = False  # True enables document-boundary attention masking
    cfg.data.batch_size = 64

    cfg.optimizer.accum_steps = 1  # handled in runner.make_train_step via jax.lax.scan
    cfg.optimizer.warmup_steps = 0
    cfg.optimizer.decay_steps = lambda: int(0.4 * cfg.max_steps)

    cfg.max_steps = 10000
    cfg.generate_every = -1
    cfg.val_every = -1
    cfg.val_at_end = False
    cfg.eval_every = -1
    cfg.eval_at_end = False
    cfg.checkpoint_every = 1000
    cfg.checkpoint_at_end = True
    cfg.checkpoint_dir = "checkpoints/my-experiment"
    cfg.resume_from = None  # None, "latest", or a local/gs:// checkpoint step path

    cfg.profiler.enabled = False
    cfg.parallel.strategy = "fsdp"  # or "dp"
    cfg.parallel.data = 16

    return cfg
```

### `model.py`

```python
from functools import partial


def init_model_weights(config, key):
    """Initialize model weights. Returns a JAX pytree."""
    ...


def make_model_forward(config, tokenizer=None):
    """Return forward(tokens, weights, mask=None) -> logits.

    This factory runs after the mesh is set, so experiments can precompute
    RoPE tables or other sharded constants once.
    """
    rope_cos, rope_sin = precompute_rope_embeddings(...)
    return partial(model_forward, config=config, rope_cos=rope_cos, rope_sin=rope_sin)


def model_forward(tokens, weights, config, rope_cos, rope_sin, mask=None):
    ...
```

Optional hooks on `model.py`:
- `make_loss_fn(forward_fn, cfg)` for auxiliary losses or custom batch semantics (default: next-token cross entropy).
- `estimate_flops_per_token(model_config, model_weights)` for custom FLOP accounting (default: excludes sparse lookup embeddings and accounts for sliding windows).

### `optimizer.py`

```python
def make_optimizer(cfg):
    """Return (optax_tx, schedule_fns_for_logging)."""
    tx = ...
    schedule_fns = {
        "lr": lr_schedule,
    }
    return tx, schedule_fns
```

Gradient accumulation (`cfg.optimizer.accum_steps`) is performed by `runner.make_train_step`, so experiments do not need to wrap `tx` in `optax.MultiSteps`.

## Shared Training Behavior

- Checkpoints save full `TrainState`: model weights, optimizer state, next step, and RNG.
- Resume is explicit with `resume_from=None`, `resume_from=latest`, or a local/`gs://` checkpoint step path; resumed runs advance the data iterator and continue `tokens_consumed`/`total_flops`.
- Periodic vs end-of-run hooks are controlled explicitly (`val_every`/`val_at_end`, `eval_every`/`eval_at_end`, `checkpoint_every`/`checkpoint_at_end`).
- Document-boundary attention masking is opt-in via `cfg.data.pack_documents = True`.
- Logging and MFU calculation are owned by the runner, not experiments.
- Profiling is opt-in with `cfg.profiler.enabled` and tracks optimizer steps.
- Data backends are selected by `cfg.data.source`; Hugging Face remains the default backend.
- Notebooks are treated as research artifacts and excluded from routine lint.

## Validation

```bash
uv run ruff check .
uv run pytest
```
