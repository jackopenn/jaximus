import jax
import jax.numpy as jnp
from jax.sharding import AxisType

import generate as gen
from tests.test_generate_jit_cache import FakeTokenizer


def test_generate_output_independent_of_other_prompt_lengths():
    jax.set_mesh(jax.make_mesh((1,), ("data",), (AxisType.Explicit,)))

    def forward(x, weights, V=16):
        # next token depends on absolute position, so any position shift from padding changes the output
        return jax.nn.one_hot((x + jnp.arange(x.shape[1])) % V, V) * weights

    def run(prompts):
        return gen.generate(jnp.ones(()), None, FakeTokenizer(), forward, prompts=prompts, max_length=10, top_k=1)

    batched = run(["ab", "abcde"])

    assert run(["ab"])["ab"] == ["0 7 1 3 6 10 15 5 12 4"] * 5
    assert batched["ab"] == ["0 7 1 3 6 10 15"] * 5
    assert batched["abcde"] == run(["abcde"])["abcde"]
