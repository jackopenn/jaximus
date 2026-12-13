# CLAUDE.md

---
## Jack Suggestions

### Overview
- Jaximus is a JAX codebase for experimenting with different LLM architectures and training methods.
- Each experiment lives in `experiments/<name>/` and contains at minimum:
    - `__init__.py`
    - `config.py` / `config_debug.py`: returns an `sws.Config`.
    - `model.py`: defines weight dataclasses, `init_model_weights(config, key)`, and `make_model_forward(config, tokenizer=None)`. Optional: `make_loss_fn(forward_fn, cfg)` and `estimate_flops_per_token(model_config, model_weights)`.
    - `optimizer.py`: defines `make_optimizer(cfg) -> (optax_tx, schedule_fns)`. Gradient accumulation is handled by `runner.make_train_step` (do not wrap in `optax.MultiSteps`).

### Model Forward Pattern
- `make_model_forward(config, tokenizer=None)` - factory returning `forward(x, weights, mask=None) -> logits`.
- Precomputes RoPE embeddings and config-derived values once after `jax.set_mesh`, binding them via `functools.partial`.
- Shared training mechanics live outside `experiments/` and work with any experiment implementing the contract.

### Style
- Don't use large comments. Max 1 line per function definition.
- Only comment if understanding the code is not trivial.
- Do not create variables if only used once, prefer inlining.
- Do not create helper functions if code is only used once, prefer inlining.
- Keep style consistent with the file.
- 120 character line limit.
- Readability over speed.
- Single-letter vars for dimensions: `D` (hidden), `N` (heads), `K` (kv_heads), `H` (head_dim), `L` (layers), `S` (seq_len), `V` (vocab), `I` (intermediate).
- Type annotations: moderate use, required for dataclass fields.
- Import order: stdlib, third-party, local (enforced by ruff).
- JAX patterns: `@jax.tree_util.register_dataclass`, `l2p()`, `jax.named_scope`.

### Linting & Testing
- `uv run ruff check .` - lint
- `uv run ruff format .` - format
- `uv run pytest` - test suite
- Config in `pyproject.toml`

### Git
- Never commit or push without explicit permission.

---
## Key Modules
- `train.py` - main training loop (logging, resume, val, CORE eval, generation, checkpointing)
- `runner.py` - `TrainState`, scan-based `make_train_step`, `make_val_step`, Orbax checkpoint helpers, `Profiler`
- `experiment.py` - `load_experiment`, `TrainConfig`, contract validation
- `data/builders.py` - tokenizer/dataset dispatch (`hf`, `array_records`, `dummy`) and document packing (`data.pack_documents`)
- `modelling/init.py` - `symmetric_uniform`, `corrected_truncated_normal`, `init_param`
- `modelling/layers/` - reusable building blocks (`norm`, `attention`, `mlp`, `position`)
- `parallel.py` - strict sharding rules (`dp`, `fsdp`) and `l2p()` (raises `KeyError` on unknown axis)
- `muon.py` - layer-sharded BF16 Newton-Schulz Muon optimizer
- `scheduler.py` - clamped WSD, linear decay, and Muon momentum schedules (work in both JAX and Python)
- `core_eval.py` - DCLM/nanochat CORE benchmark evaluation
- `generate.py` - JIT-cached, right-padded text generation/sampling
