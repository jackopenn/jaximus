# pyright: reportAttributeAccessIssue=false, reportOperatorIssue=false
from sws import Config as Config


def get_config():
    """Debug config for local testing."""
    cfg = Config()
    cfg.experiment = "experiments.value_embeddings"
    cfg.seed = 42
    cfg.exp_name = "value-embeddings-debug"

    cfg.model.vocab_size = 50304
    cfg.model.num_layers = 4
    cfg.model.hidden_dim = lambda: cfg.model.num_layers * 64
    cfg.model.num_attention_heads = lambda: max(1, (cfg.model.hidden_dim + 127) // 128)
    cfg.model.num_key_value_heads = lambda: cfg.model.num_attention_heads
    cfg.model.head_dim = 128
    cfg.model.intermediate_dim = lambda: 4 * cfg.model.hidden_dim
    cfg.model.max_seq_len = 256
    cfg.model.rope_theta = 10000.0
    cfg.model.norm_epsilon = 1e-6
    cfg.model.value_residuals = "learnt"  # None, "fixed", or "learnt"
    cfg.model.value_residuals_every_layer = 1  # Apply every n layers (last layer always)
    cfg.model.value_embeddings = True  # Enable learned value embeddings
    cfg.model.value_embeddings_every_layer = 2  # Apply every n layers (last layer always)
    cfg.model.value_embeddings_use_gate = True  # Use input-dependent gating vs fixed lambda
    cfg.model.value_embeddings_gate_channels = 32  # Input channels for gate computation

    cfg.data.source = "hf"
    cfg.data.hf_name = ["HuggingFaceFW/fineweb-edu", "sample-10BT"]
    cfg.data.tokenizer_name = "gpt2"
    cfg.data.max_length = lambda: cfg.model.max_seq_len
    cfg.data.pack_documents = False
    cfg.data.batch_size = 4

    cfg.optimizer.accum_steps = 1
    cfg.optimizer.warmup_steps = 0
    cfg.optimizer.decay_steps = lambda: int(0.4 * cfg.max_steps)
    cfg.optimizer.momentum_start = 0.85
    cfg.optimizer.momentum_end = 0.95
    cfg.optimizer.momentum_warmup_steps = 300
    cfg.optimizer.embed.peak_lr = lambda: 0.3 * ((cfg.model.hidden_dim / 768) ** -0.5)
    cfg.optimizer.unembed.peak_lr = lambda: 0.004 * ((cfg.model.hidden_dim / 768) ** -0.5)
    cfg.optimizer.other.peak_lr = 0.02

    cfg.max_steps = 5
    cfg.generate_every = 10
    cfg.val_every = -1
    cfg.val_batches = 0
    cfg.eval_every = lambda: cfg.max_steps
    cfg.eval_max_per_task = 10
    cfg.eval_batch_size = 4
    cfg.eval_data_path = "cache"
    cfg.checkpoint_every = -1
    cfg.checkpoint_dir = "checkpoints"
    cfg.checkpoint_max_to_keep = 1
    cfg.resume_from = None
    cfg.profiler.enabled = False
    cfg.profiler.start_step = 10
    cfg.profiler.stop_step = 20
    cfg.xpu = "v4"
    cfg.wandb = False
    cfg.wandb_project = "value-embeddings"

    cfg.parallel.strategy = "dp"
    cfg.parallel.data = 1

    return cfg
