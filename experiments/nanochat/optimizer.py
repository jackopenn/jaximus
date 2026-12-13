import jax
import optax

from muon import muon
from scheduler import (
    linear_decay_schedule,
    muon_momentum_schedule,
    warmup_stable_decay_schedule,
)


def make_optimizer(cfg):
    """Create partitioned optimizer with Complete(d)P scaling. Returns (optimizer, schedule_fns_for_logging)."""
    m_N = cfg.model.hidden_dim / cfg.model.completedp.base_width
    m_L = cfg.model.num_layers / cfg.model.completedp.base_depth
    warmup_steps = int(cfg.optimizer.warmup_ratio * cfg.max_steps)
    decay_steps = int(cfg.optimizer.warmdown_ratio * cfg.max_steps)

    embed_lr = cfg.optimizer.embed.peak_lr
    unembed_lr = cfg.optimizer.unembed.peak_lr / m_N
    resid_lr = cfg.optimizer.scalar.peak_lr * 0.01
    x0_lr = cfg.optimizer.scalar.peak_lr
    ve_gate_lr = cfg.optimizer.scalar.peak_lr * 0.04
    matrix_lr = cfg.optimizer.matrix.peak_lr
    weight_decay = cfg.optimizer.weight_decay * m_N
    if jax.process_index() == 0:
        print(f"Complete(d)P optimizer: m_N={m_N:.4f}, m_L={m_L:.4f}, alpha={cfg.model.completedp.alpha}")
        print(
            f"  LRs: embed={embed_lr:.4f}, unembed={unembed_lr:.6f}, resid={resid_lr:.4f}, "
            f"x0={x0_lr:.4f}, ve_gate={ve_gate_lr:.4f}, matrix={matrix_lr:.4f}"
        )
        print(f"  weight_decay={weight_decay:.4f}")

    def make_schedule(peak_lr):
        return warmup_stable_decay_schedule(peak_lr, warmup_steps, decay_steps, cfg.max_steps)

    def router(state):
        def route_path(path, _):
            if len(path) == 0:
                return "matrix"
            names = [getattr(p, "name", None) for p in path]
            if names[0] in ("embed", "value_embeds"):
                return "embed"
            if names[0] == "unembed":
                return "unembed"
            if names[0] == "resid_lambdas":
                return "resid"
            if names[0] == "x0_lambdas":
                return "x0"
            if "ve_gate" in names:
                return "ve_gate"
            return "matrix"

        return jax.tree.map_with_path(route_path, state)

    momentum_schedule = muon_momentum_schedule(
        cfg.optimizer.momentum_start, cfg.optimizer.momentum_end, cfg.optimizer.momentum_warmup_steps
    )
    wd_schedule = linear_decay_schedule(weight_decay, cfg.max_steps)

    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.partition(
            {
                "embed": optax.adamw(
                    learning_rate=make_schedule(embed_lr),
                    weight_decay=0.0,
                    eps=1e-10 / m_N,
                    b1=cfg.optimizer.adam_beta1,
                    b2=cfg.optimizer.adam_beta2,
                ),
                "unembed": optax.adamw(
                    learning_rate=make_schedule(unembed_lr),
                    weight_decay=0.0,
                    eps=1e-10 / m_N,
                    b1=cfg.optimizer.adam_beta1,
                    b2=cfg.optimizer.adam_beta2,
                ),
                "resid": optax.adamw(
                    learning_rate=make_schedule(resid_lr),
                    weight_decay=0.0,
                    eps=1e-10,
                    b1=cfg.optimizer.adam_beta1,
                    b2=cfg.optimizer.adam_beta2,
                ),
                "x0": optax.adamw(
                    learning_rate=make_schedule(x0_lr),
                    weight_decay=0.0,
                    eps=1e-10,
                    b1=0.96,
                    b2=0.95,
                ),
                "ve_gate": optax.adamw(
                    learning_rate=make_schedule(ve_gate_lr),
                    weight_decay=0.0,
                    eps=1e-10,
                    b1=cfg.optimizer.adam_beta1,
                    b2=cfg.optimizer.adam_beta2,
                ),
                "matrix": optax.inject_hyperparams(muon)(
                    learning_rate=make_schedule(matrix_lr),
                    nesterov=True,
                    layer_sharding=True,
                    beta=momentum_schedule,
                    weight_decay=wd_schedule,
                ),
            },
            router,
        ),
    )
    if cfg.optimizer.accum_steps > 1:
        tx = optax.MultiSteps(tx, every_k_schedule=cfg.optimizer.accum_steps)

    schedule_fns = {
        "lr_embed": make_schedule(embed_lr),
        "lr_unembed": make_schedule(unembed_lr),
        "lr_resid": make_schedule(resid_lr),
        "lr_x0": make_schedule(x0_lr),
        "lr_ve_gate": make_schedule(ve_gate_lr),
        "lr_matrix": make_schedule(matrix_lr),
        "momentum_matrix": momentum_schedule,
    }

    return tx, schedule_fns
