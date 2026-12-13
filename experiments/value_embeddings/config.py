# pyright: reportAttributeAccessIssue=false, reportOperatorIssue=false
from sws import Config


def get_config():
    """Base config. Hardcodes: no bias, MLP, RMSNorm pre-norm, RoPE, QK norm, softcap=15, relu_squared, bf16."""
    cfg = Config()
    cfg.experiment = "experiments.value_embeddings"
    cfg.seed = 42
    cfg.exp_name = "value-embeddings-base"

    cfg.model.vocab_size = 50304
    cfg.model.num_layers = 20
    cfg.model.hidden_dim = lambda: cfg.model.num_layers * 64
    cfg.model.num_attention_heads = lambda: max(1, (cfg.model.hidden_dim + 127) // 128)
    cfg.model.num_key_value_heads = lambda: cfg.model.num_attention_heads
    cfg.model.head_dim = 128
    cfg.model.intermediate_dim = lambda: 4 * cfg.model.hidden_dim
    cfg.model.max_seq_len = 2048
    cfg.model.rope_theta = 10000.0
    cfg.model.norm_epsilon = 1e-6
    cfg.model.value_residuals = None  # None, "fixed", or "learnt"
    cfg.model.value_residuals_every_layer = 1  # Apply every n layers (last layer always)
    cfg.model.value_embeddings = True # Enable learned value embeddings
    cfg.model.value_embeddings_every_layer = 2  # Apply every n layers (last layer always)
    cfg.model.value_embeddings_use_gate = True  # Use input-dependent gating vs fixed lambda
    cfg.model.value_embeddings_gate_channels = 32  # Input channels for gate computation

    cfg.data.source = "hf"
    cfg.data.hf_name = ["HuggingFaceFW/fineweb-edu", "sample-100BT"]
    cfg.data.tokenizer_name = "gpt2"
    cfg.data.max_length = lambda: cfg.model.max_seq_len
    cfg.data.pack_documents = False
    cfg.data.batch_size = 64

    cfg.optimizer.accum_steps = 4
    cfg.optimizer.warmup_steps = 0
    cfg.optimizer.decay_steps = lambda: int(0.4 * cfg.max_steps)
    cfg.optimizer.momentum_start = 0.85
    cfg.optimizer.momentum_end = 0.95
    cfg.optimizer.momentum_warmup_steps = 300
    cfg.optimizer.embed.peak_lr = lambda: 0.3 * ((cfg.model.hidden_dim / 768) ** -0.5)
    cfg.optimizer.unembed.peak_lr = lambda: 0.004 * ((cfg.model.hidden_dim / 768) ** -0.5)
    cfg.optimizer.other.peak_lr = 0.02

    cfg.max_steps = int(3.82e9 // 524288)
    cfg.generate_every = 500
    cfg.val_every = -1
    cfg.val_batches = 0
    cfg.eval_every = 1000
    cfg.eval_max_per_task = 500
    cfg.eval_batch_size = 128
    cfg.eval_data_path = "cache"
    cfg.checkpoint_every = 5000
    cfg.checkpoint_dir = "gs://trm-jax-123/jaximus/checkpoints/value-embeddings-base"
    cfg.checkpoint_max_to_keep = 1
    cfg.resume_from = None
    cfg.profiler.enabled = False
    cfg.profiler.start_step = 10
    cfg.profiler.stop_step = 20
    cfg.xpu = "v4"
    cfg.wandb = True
    cfg.wandb_project = "value-embeddings"

    cfg.parallel.strategy = "fsdp"
    cfg.parallel.data = 16

    return cfg
