from jax.sharding import PartitionSpec as P

SHARDING_RULES = {
    "dp": {
        "batch": "data",
        "seq": None,
        "model_vocab": None,
        "model_embed": None,
        "model_intermediate": None,
        "model_q": None,
        "model_kv": None,
        "model_head": None,
        "head_embed": None,
        "model_engram_vocab": None,
        "model_engram_embed": None,
        "model_engram_hidden": None,
        "act_seq": None,
        "act_embed": None,
        "act_q": None,
        "act_kv": None,
        "act_head": None,
        "act_intermediate": None,
        "act_vocab": None,
    },
    "fsdp": {
        "batch": "data",
        "seq": None,
        "model_vocab": "data",
        "model_embed": None,
        "model_intermediate": "data",
        "model_q": "data",
        "model_kv": "data",
        "model_head": "data",
        "head_embed": None,
        "model_engram_vocab": "data",
        "model_engram_embed": None,
        "model_engram_hidden": "data",
        "act_seq": None,
        "act_embed": None,
        "act_q": None,
        "act_kv": None,
        "act_head": None,
        "act_intermediate": None,
        "act_vocab": None,
    },
}

_current_rules = SHARDING_RULES["dp"]


def set_sharding_strategy(strategy):
    """Sets the sharding strategy by name ('dp' or 'fsdp')."""
    global _current_rules
    if strategy not in SHARDING_RULES:
        raise ValueError(f"Unknown strategy: {strategy}. Must be one of {list(SHARDING_RULES.keys())}")
    _current_rules = SHARDING_RULES[strategy]


def l2p(logical_axes):
    """Convert logical axes to physical PartitionSpec using current rules. None axes stay replicated."""
    unknown = [axis for axis in logical_axes if axis is not None and axis not in _current_rules]
    if unknown:
        raise KeyError(f"Unknown logical axes {unknown}; add them to SHARDING_RULES in parallel.py")
    return P(*[None if axis is None else _current_rules[axis] for axis in logical_axes])
