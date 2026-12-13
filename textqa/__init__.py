# Import the bundled mlx-vlm (mlx_vlm/mlx_vlm). Without this, running from the
# repository root imports the mlx_vlm/ folder there as an empty package.
import sys
from pathlib import Path

_MLX_VLM = str(Path(__file__).resolve().parents[1] / "mlx_vlm")
if _MLX_VLM not in sys.path:
    sys.path.insert(0, _MLX_VLM)
