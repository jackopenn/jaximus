# pyright: reportAttributeAccessIssue=false, reportOperatorIssue=false
from sws import Config as Config


def get_config():
    """Debug config for local testing."""
    cfg = Config()
    cfg.experiment = "experiments.nanochat"
    cfg.seed = 42
    cfg.exp_name = "nanochat100-debug"

    cfg.model.vocab_size = 50304
    cfg.model.num_layers = 1
    cfg.model.hidden_dim = lambda: cfg.model.num_layers * 64
    cfg.model.num_attention_heads = lambda: max(1, (cfg.model.hidden_dim + 127) // 128)
    cfg.model.num_key_value_heads = lambda: cfg.model.num_attention_heads
    cfg.model.head_dim = 128
    cfg.model.intermediate_dim = lambda: 4 * cfg.model.hidden_dim
    cfg.model.max_seq_len = 256
    cfg.model.rope_theta = 10000.0
    cfg.model.norm_epsilon = 1e-6
    cfg.model.window_pattern = "SSSL"
    cfg.model.completedp.base_width = 768
    cfg.model.completedp.base_depth = 12
    cfg.model.completedp.alpha = 0.5
    cfg.model.completedp.base_std = 1.0
    cfg.model.completedp.base_embed_std = 1.0
    cfg.model.completedp.base_unembed_std = 0.001

    cfg.data.source = "hf"
    cfg.data.hf_name = ["HuggingFaceFW/fineweb-edu", "sample-10BT"]
    cfg.data.tokenizer_name = "gpt2"
    cfg.data.max_length = lambda: cfg.model.max_seq_len
    cfg.data.pack_documents = False
    cfg.data.batch_size = 4

    cfg.optimizer.accum_steps = 1
    cfg.optimizer.warmup_ratio = 0.0
    cfg.optimizer.warmdown_ratio = 0.5
    cfg.optimizer.momentum_start = 0.85
    cfg.optimizer.momentum_end = 0.95
    cfg.optimizer.momentum_warmup_steps = 300
    cfg.optimizer.embed.peak_lr = 0.3
    cfg.optimizer.unembed.peak_lr = 0.004
    cfg.optimizer.matrix.peak_lr = 0.02
    cfg.optimizer.scalar.peak_lr = 0.5
    cfg.optimizer.adam_beta1 = 0.8
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.2

    cfg.max_steps = 5
    cfg.generate_every = 10
    cfg.val_every = -1
    cfg.val_at_end = False
    cfg.val_batches = 2
    cfg.eval_every = -1
    cfg.eval_at_end = False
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
    cfg.wandb_project = "nanochat"

    cfg.parallel.strategy = "dp"
    cfg.parallel.data = 1

    return cfg
