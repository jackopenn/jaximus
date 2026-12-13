from jax import numpy as jnp


def warmup_stable_decay_schedule(peak_value, warmup_steps, decay_steps, max_steps):
    """LR schedule: warmup -> stable -> linear decay (clamped to [0, peak_value])."""
    decay_start = max_steps - decay_steps

    def schedule(step):
        if isinstance(step, (int, float)):
            if warmup_steps > 0 and step < warmup_steps:
                return float(peak_value * max(step, 0) / warmup_steps)
            if step < decay_start:
                return float(peak_value)
            decay_pct = min(max((step - decay_start) / max(decay_steps, 1), 0.0), 1.0)
            return float(peak_value * (1.0 - decay_pct))
        warmup_val = peak_value * jnp.maximum(step, 0) / max(warmup_steps, 1)
        decay_pct = jnp.clip((step - decay_start) / max(decay_steps, 1), 0.0, 1.0)
        decay_val = peak_value * (1.0 - decay_pct)
        return jnp.where(step < warmup_steps, warmup_val, jnp.where(step < decay_start, peak_value, decay_val))

    return schedule


def muon_momentum_schedule(start, end, warmup_steps):
    """Linear momentum warmup from start to end over warmup_steps."""

    def schedule(step):
        if isinstance(step, (int, float)):
            frac = 1.0 if warmup_steps <= 0 else min(max(step / warmup_steps, 0.0), 1.0)
            return float((1.0 - frac) * start + frac * end)
        if warmup_steps <= 0:
            return jnp.asarray(end, dtype=jnp.float32)
        frac = jnp.clip(step / warmup_steps, 0.0, 1.0)
        return (1.0 - frac) * start + frac * end

    return schedule


def linear_decay_schedule(peak_value, max_steps):
    """Linear decay from peak_value to 0 over max_steps (clamped at 0)."""

    def schedule(step):
        if isinstance(step, (int, float)):
            frac = min(max(step / max(max_steps, 1), 0.0), 1.0)
            return float(peak_value * (1.0 - frac))
        frac = jnp.clip(step / max(max_steps, 1), 0.0, 1.0)
        return peak_value * (1.0 - frac)

    return schedule
