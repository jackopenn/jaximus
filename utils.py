import re
from datetime import datetime

import jax


def get_xpu_peak_flops(xpu_name):
    if xpu_name == "H100":
        return 1979e12 / 2  # SXM BF16 dense
    elif xpu_name == "B200":
        return 2250e12  # BF16 dense
    elif xpu_name == "A100":
        return 624e12 / 2
    elif xpu_name == "5090":
        return 209.5e12  # BF16 FP32-accum dense
    elif xpu_name == "v6e":
        return 918e12
    elif xpu_name == "v5p":
        return 459e12
    elif xpu_name == "v5e":
        return 197e12
    elif xpu_name == "v4":
        return 275e12
    elif xpu_name == "cpu":
        return 1e12
    else:
        raise ValueError(f"don't have peak flops for {xpu_name}")


def pretty_print_samples(samples):
    for prompt, samples_list in samples.items():
        print(f"prompt: {prompt}")
        for i, sample in enumerate(samples_list):
            clean = re.sub(r"^(?:<\|endoftext\|>)+", "", sample)
            print(f"sample {i}: {clean}")
        print()


def pretty_print_model(weights, indent=0):
    """Print model weight shapes/sharding. For lists, only prints first element."""
    prefix = "    " * indent
    if weights is None:
        return
    if hasattr(weights, "__dataclass_fields__"):
        for name in weights.__dataclass_fields__:
            val = getattr(weights, name)
            if val is None:
                continue
            print(f"{prefix}{name}:")
            pretty_print_model(val, indent + 1)
    elif isinstance(weights, list) and len(weights) > 0:
        print(f"{prefix}[0]:")
        pretty_print_model(weights[0], indent + 1)
    elif hasattr(weights, "shape"):
        print(f"{prefix}{jax.typeof(weights)}")


# https://github.com/karpathy/nanochat/blob/bc51da8baca66c54606bdd75c861c82ced90dcb0/nanochat/common.py#L183C1-L190C13
class DummyWandb:
    def __init__(self):
        self.id = datetime.now().strftime("%Y%m%d_%H%M%S")

    def log(self, *args, **kwargs):
        pass

    def log_artifact(self, *args, **kwargs):
        pass

    def log_model(self, *args, **kwargs):
        pass

    def finish(self):
        pass


class DummyLogger:
    def log(self, *args, **kwargs):
        pass

    def flush(self):
        pass


class MetricLogger:
    def __init__(
        self,
        batch_size,
        accum_steps,
        sequence_length,
        num_flops_per_token,
        xpu_name,
        max_steps,
        wandb_run,
        start_step: int = 1,
    ):
        self.num_flops_per_token = float(num_flops_per_token)
        self.wandb_run = wandb_run
        self.tokens_per_batch = batch_size * accum_steps * sequence_length
        self.num_devices = jax.device_count()
        self.xpu_peak_flops = get_xpu_peak_flops(xpu_name) * self.num_devices
        self.prev_metrics = None
        completed_steps = max(0, start_step - 1)
        self.tokens_consumed = completed_steps * self.tokens_per_batch
        self.max_steps = max_steps
        self.flops_per_step = num_flops_per_token * batch_size * accum_steps * sequence_length
        self.total_flops = completed_steps * self.flops_per_step

    def _human_format(self, num: float, divide_by_1024: bool = False) -> str:
        # https://github.com/huggingface/nanotron/blob/7bc9923285a03069ebffe994379a311aceaea546/src/nanotron/logging/base.py#L268
        if abs(num) < 1:
            return "{:.3g}".format(num)
        SIZES = ["", "K", "M", "B", "T", "P", "E"]
        num = float("{:.3g}".format(num))
        i = 0
        while abs(num) >= 1000 and i < len(SIZES) - 1:
            num /= 1000.0 if not divide_by_1024 else 1024.0
            i += 1
        return "{}{}".format("{:f}".format(num).rstrip("0").rstrip("."), SIZES[i])

    def _pretty_print(self, metrics, step):
        pct = step / self.max_steps * 100
        print_string = f"step: {step}/{self.max_steps} ({pct:.2f}%), loss: {self._human_format(metrics['loss'])}"
        for k, v in metrics.items():
            if k != "loss":
                print_string += f", {k}: {self._human_format(v)}"
        print(print_string)

    def _log(self, metrics):
        step = metrics.pop("step")
        # move to cpu - to not block
        metrics = jax.tree_util.tree_map(lambda x: float(x), metrics)
        self.total_flops += self.flops_per_step
        metrics["total_flops"] = self.total_flops
        metrics["tokens_consumed"] = self.tokens_consumed
        metrics["tokens_per_second"] = self.tokens_per_batch / metrics["step_time"]
        metrics["tokens_per_second_per_device"] = metrics["tokens_per_second"] / self.num_devices
        metrics["mfu"] = ((self.num_flops_per_token * metrics["tokens_per_second"]) / self.xpu_peak_flops) * 100
        self._pretty_print(metrics, step)
        self.wandb_run.log(metrics, step=step)

    def log(self, metrics):
        self.prev_metrics, log_metrics = metrics, self.prev_metrics
        if log_metrics:
            self._log(log_metrics)
        self.tokens_consumed += self.tokens_per_batch

    def flush(self):
        if self.prev_metrics:
            self._log(self.prev_metrics)
