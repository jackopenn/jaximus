import importlib
import inspect
from dataclasses import dataclass
from typing import Any, Callable


def cfg_get(obj: Any, name: str, default: Any = None) -> Any:
    """Read an optional field from a finalized sws config."""
    try:
        return getattr(obj, name)
    except AttributeError:
        return default


@dataclass(frozen=True)
class CheckpointConfig:
    directory: str
    every: int
    resume_from: str | None
    max_to_keep: int


@dataclass(frozen=True)
class ProfilerConfig:
    enabled: bool
    start_step: int
    stop_step: int
    directory: str


@dataclass(frozen=True)
class DataConfig:
    source: str
    tokenizer_name: str | None
    sequence_length: int
    batch_size: int


@dataclass(frozen=True)
class TrainConfig:
    experiment: str
    seed: int
    exp_name: str
    max_steps: int
    generate_every: int
    eval_every: int
    eval_at_end: bool
    val_every: int
    val_at_end: bool
    val_batches: int
    eval_max_per_task: int
    eval_batch_size: int
    eval_data_path: str
    wandb: bool
    wandb_project: str
    xpu: str
    checkpoint: CheckpointConfig
    checkpoint_at_end: bool
    profiler: ProfilerConfig
    data: DataConfig


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    config: Any
    model_module: Any
    optimizer_module: Any
    init_model_weights: Callable
    make_model_forward: Callable
    make_optimizer: Callable
    make_loss_fn: Callable | None = None
    estimate_flops_per_token: Callable | None = None


def make_train_config(cfg: Any) -> TrainConfig:
    data = cfg.data
    checkpoint = cfg_get(cfg, "checkpoint", None)
    profiler = cfg_get(cfg, "profiler", None)
    eval_every = cfg_get(cfg, "eval_every", -1)
    val_every = cfg_get(cfg, "val_every", -1)
    checkpoint_every = cfg_get(checkpoint, "every", cfg_get(cfg, "checkpoint_every", -1))

    return TrainConfig(
        experiment=cfg.experiment,
        seed=cfg_get(cfg, "seed", 0),
        exp_name=cfg_get(cfg, "exp_name", cfg.experiment.split(".")[-1]),
        max_steps=cfg.max_steps,
        generate_every=cfg_get(cfg, "generate_every", -1),
        eval_every=eval_every,
        eval_at_end=cfg_get(cfg, "eval_at_end", eval_every > 0),
        val_every=val_every,
        val_at_end=cfg_get(cfg, "val_at_end", val_every > 0),
        val_batches=cfg_get(cfg, "val_batches", 0),
        eval_max_per_task=cfg_get(cfg, "eval_max_per_task", -1),
        eval_batch_size=cfg_get(cfg, "eval_batch_size", 256),
        eval_data_path=cfg_get(cfg, "eval_data_path", "cache"),
        wandb=cfg_get(cfg, "wandb", False),
        wandb_project=cfg_get(cfg, "wandb_project", "transformers"),
        xpu=cfg_get(cfg, "xpu", "v4"),
        checkpoint=CheckpointConfig(
            directory=cfg_get(checkpoint, "dir", cfg_get(cfg, "checkpoint_dir", "checkpoints")),
            every=checkpoint_every,
            resume_from=cfg_get(checkpoint, "resume_from", cfg_get(cfg, "resume_from", None)),
            max_to_keep=cfg_get(checkpoint, "max_to_keep", cfg_get(cfg, "checkpoint_max_to_keep", 1)),
        ),
        checkpoint_at_end=cfg_get(cfg, "checkpoint_at_end", checkpoint_every > 0),
        profiler=ProfilerConfig(
            enabled=cfg_get(profiler, "enabled", False),
            start_step=cfg_get(profiler, "start_step", 10),
            stop_step=cfg_get(profiler, "stop_step", 20),
            directory=cfg_get(profiler, "dir", "profiles"),
        ),
        data=DataConfig(
            source=cfg_get(data, "source", "hf"),
            tokenizer_name=cfg_get(data, "tokenizer_name", None),
            sequence_length=cfg_get(data, "max_length", cfg_get(data, "sequence_length", 2048)),
            batch_size=cfg_get(data, "batch_size", 1),
        ),
    )


def _require_callable(module: Any, name: str, experiment_name: str) -> Callable:
    value = getattr(module, name, None)
    if not callable(value):
        raise AttributeError(f"{experiment_name}.{module.__name__.split('.')[-1]} must define callable {name}()")
    return value


def _validate_forward_factory(factory: Callable, experiment_name: str) -> None:
    signature = inspect.signature(factory)
    params = list(signature.parameters.values())
    if not params:
        raise TypeError(f"{experiment_name}.model.make_model_forward must accept config as its first argument")
    if len(params) < 2:
        raise TypeError(
            f"{experiment_name}.model.make_model_forward must accept (config, tokenizer=None); "
            "update the experiment instead of relying on trainer compatibility shims"
        )
    tokenizer_param = params[1]
    if tokenizer_param.default is inspect.Parameter.empty:
        raise TypeError(f"{experiment_name}.model.make_model_forward second argument must default to None")


def load_experiment(cfg: Any) -> ExperimentSpec:
    model_module = importlib.import_module(f"{cfg.experiment}.model")
    optimizer_module = importlib.import_module(f"{cfg.experiment}.optimizer")

    init_model_weights = _require_callable(model_module, "init_model_weights", cfg.experiment)
    make_model_forward = _require_callable(model_module, "make_model_forward", cfg.experiment)
    make_optimizer = _require_callable(optimizer_module, "make_optimizer", cfg.experiment)
    _validate_forward_factory(make_model_forward, cfg.experiment)

    make_loss_fn = getattr(model_module, "make_loss_fn", None)
    if make_loss_fn is not None and not callable(make_loss_fn):
        raise TypeError(f"{cfg.experiment}.model.make_loss_fn exists but is not callable")

    estimate_flops_per_token = getattr(model_module, "estimate_flops_per_token", None)
    if estimate_flops_per_token is not None and not callable(estimate_flops_per_token):
        raise TypeError(f"{cfg.experiment}.model.estimate_flops_per_token exists but is not callable")

    return ExperimentSpec(
        name=cfg.experiment,
        config=cfg,
        model_module=model_module,
        optimizer_module=optimizer_module,
        init_model_weights=init_model_weights,
        make_model_forward=make_model_forward,
        make_optimizer=make_optimizer,
        make_loss_fn=make_loss_fn,
        estimate_flops_per_token=estimate_flops_per_token,
    )


def validate_optimizer_result(result: Any, experiment_name: str) -> tuple[Any, dict[str, Callable]]:
    if not isinstance(result, tuple) or len(result) != 2:
        raise TypeError(f"{experiment_name}.optimizer.make_optimizer must return (optax_tx, schedule_fns)")
    tx, schedule_fns = result
    if not isinstance(schedule_fns, dict):
        raise TypeError(f"{experiment_name}.optimizer.make_optimizer must return schedule_fns as a dict")
    for name, fn in schedule_fns.items():
        if not callable(fn):
            raise TypeError(f"{experiment_name}.optimizer schedule {name!r} is not callable")
    return tx, schedule_fns
