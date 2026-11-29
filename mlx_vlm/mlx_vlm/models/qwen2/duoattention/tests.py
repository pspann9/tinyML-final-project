import mlx.core as mx

from mlx_vlm.models.qwen2.config import ModelConfig
from mlx_vlm.models.qwen2.language import Attention, DuoAttention


def get_config():
    return ModelConfig(
        model_type="qwen2",
        hidden_size=896,
        num_hidden_layers=24,
        intermediate_size=4864,
        num_attention_heads=14,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=151936,
    )


def test_output_shape():
    config = get_config()
    attention = DuoAttention(config)

    x = mx.random.normal((1, 32, 896))
    output = attention(x, mask="causal")

    mx.eval(output)

    assert output.shape == x.shape
    
def test_attention_equivalence():
    config = get_config()

    original = Attention(config)
    duo = DuoAttention(config)

    duo.update(original.parameters())

    x = mx.random.normal((1, 32, 896))

    expected = original(x, mask="causal")
    actual = duo(x, mask="causal")

    mx.eval(expected, actual)

    assert mx.allclose(
        expected,
        actual,
        atol=1e-5,
        rtol=1e-5,
    ).item()