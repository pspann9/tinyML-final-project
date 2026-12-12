import sys
from pathlib import Path

import pytest

# Import the mlx_vlm package from this repo. Without this, the outer
# `mlx_vlm/` folder at the project root can shadow the real package.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "mlx_vlm"))

ONEVISION_MODEL = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"


@pytest.fixture(scope="session")
def onevision():
    """The real checkpoint, loaded once for the whole test run."""
    from mlx_vlm import load

    model, processor = load(ONEVISION_MODEL)
    return model, processor


@pytest.fixture
def lm(onevision):
    """The OneVision language model, switched back to baseline after each test."""
    from mlx_vlm.models.qwen2.duoattention.head_selection import set_duo_attention

    language_model = onevision[0].language_model
    set_duo_attention(language_model, False)
    yield language_model
    set_duo_attention(language_model, False)
