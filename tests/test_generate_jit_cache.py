import jax
import jax.numpy as jnp
from jax.sharding import AxisType

import eval as core_eval
import generate as gen


class FakeTokenizer:
    bos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [1 + (ord(c) % 7) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(int(i)) for i in ids)

    def batch_decode(self, rows, skip_special_tokens=False):
        return [self.decode(r) for r in rows]


def make_forward(traces, V=16):
    def forward(x, weights):
        traces.append(1)
        return jax.nn.one_hot((x + 1) % V, V) * weights

    return forward


def test_eval_step_compiles_once_across_calls():
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))
    traces = []
    forward, weights, x = make_forward(traces), jnp.ones(()), jnp.zeros((2, 4), dtype=jnp.int32)

    for _ in range(3):
        core_eval.make_eval_step(forward, weights)(x)

    assert len(traces) == 1


def test_generate_compiles_once_across_calls():
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))
    traces = []
    forward = make_forward(traces)

    for _ in range(3):
        out = gen.generate(jnp.ones(()), None, FakeTokenizer(), forward, prompts=["ab"], max_length=6, top_k=1)

    assert len(traces) == 1
    assert out["ab"] == ["0 7 1 2 3 4"] * 5
