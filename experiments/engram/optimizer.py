import jax
import optax

from muon import muon
from scheduler import warmup_stable_decay_schedule


def _get_optimizer_group(path):
    """Classify weight path into optimizer group: engram, scalar, embed, or other (muon)."""
    names = [getattr(p, "name", None) for p in path]
    if "engram" in names and "embeddings" in names:
        return "engram"
    if "conv_weight" in names:
        return "scalar"
    if names[0] in ("embed", "unembed"):
        return "embed"
    return "other"


def make_optimizer(cfg):
    """Create partitioned optimizer with Muon for weights and AdamW for embeddings/scalars."""
    opt = cfg.optimizer
    base_lr = warmup_stable_decay_schedule(opt.peak_lr, opt.warmup_steps, opt.decay_steps, cfg.max_steps)
    engram_lr = warmup_stable_decay_schedule(
        opt.peak_lr * opt.engram_lr_multiplier, opt.warmup_steps, opt.decay_steps, cfg.max_steps
    )

    tx = optax.chain(
        optax.clip_by_global_norm(opt.clip_grad_norm),
        optax.partition(
            {
                "embed": optax.adamw(
                    learning_rate=base_lr,
                    weight_decay=opt.weight_decay,
                    eps=1e-8,
                    b1=0.9,
                    b2=0.95,
                ),
                "engram": optax.adamw(
                    learning_rate=engram_lr,
                    weight_decay=opt.engram_weight_decay,
                    eps=1e-8,
                    b1=0.9,
                    b2=0.95,
                ),
                "scalar": optax.adamw(
                    learning_rate=base_lr,
                    weight_decay=0.0,
                    eps=1e-8,
                    b1=0.9,
                    b2=0.95,
                ),
                "other": muon(
                    learning_rate=base_lr,
                    weight_decay=opt.weight_decay,
                    nesterov=True,
                    layer_sharding=True,
                    eps=1e-8,
                    adjust_lr_fn="match_rms_adamw",
                ),
            },
            lambda state: jax.tree.map_with_path(lambda path, _: _get_optimizer_group(path), state),
        ),
    )
    if opt.accum_steps > 1:
        tx = optax.MultiSteps(tx, every_k_schedule=opt.accum_steps)

    schedule_fns = {
        "lr_embed": base_lr,
        "lr_engram": engram_lr,
        "lr_scalar": base_lr,
        "lr_other": base_lr,
    }

    return tx, schedule_fns
