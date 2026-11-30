"""Run `mlx_vlm.generate` with DuoAttention switched on.

Takes every normal `python -m mlx_vlm.generate` argument, plus:

  --sparsity      Use the trained gates: make this fraction of heads
                  streaming, e.g. 0.5 (the highest gates stay retrieval).
  --gates         Gates file for --sparsity, from a training run, e.g.
                  mlx_vlm/models/qwen2/duoattention/runs/lam0.5/gates.npy
  --duo-heads     Or give retrieval heads directly: a JSON file path or inline
                  JSON, either one list per layer: [[0, 1], [], [1], ...]
                  or one list for every layer:     [0]
  Omit both to keep all heads as retrieval heads (same output as the
  baseline, useful as a sanity check).
  --sink-size     Attention-sink tokens kept by streaming heads (default 64).
  --recent-size   Recent tokens kept by streaming heads (default 256).

Example (from the mlx_vlm folder):
  python ../demo/duo_generate.py \
    --model llava-hf/llava-onevision-qwen2-0.5b-ov-hf \
    --video ../data/video/test/video.mp4 --fps 1.0 \
    --prompt "Describe what happens in this video." --max-tokens 100 \
    --sparsity 0.5 --gates mlx_vlm/models/qwen2/duoattention/runs/lam0.5/gates.npy
"""

import argparse
import json
import sys
from pathlib import Path

# Import the mlx_vlm package from this repo.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mlx_vlm"))

from mlx_vlm.generate import dispatch  # noqa: E402
from mlx_vlm.models.qwen2.duoattention.head_selection import (  # noqa: E402
    set_duo_attention,
)


def parse_duo_heads(value, num_layers):
    if value is None:
        return None
    path = Path(value)
    heads = json.loads(path.read_text() if path.is_file() else value)
    if all(isinstance(h, int) for h in heads):  # one list for every layer
        heads = [heads] * num_layers
    return heads


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--duo-heads", default=None)
    parser.add_argument("--sparsity", type=float, default=None)
    parser.add_argument("--gates", default=None)
    parser.add_argument("--sink-size", type=int, default=64)
    parser.add_argument("--recent-size", type=int, default=256)
    duo_args, generate_args = parser.parse_known_args()

    original_load = dispatch.load

    def load_with_duo(*args, **kwargs):
        model, processor = original_load(*args, **kwargs)
        language_model = model.language_model
        if not hasattr(language_model.layers[0], "use_duo"):
            raise SystemExit(
                f"DuoAttention isn't wired into {type(model).__module__}; "
                "use a LLaVA-OneVision (Qwen2) checkpoint."
            )
        heads = parse_duo_heads(duo_args.duo_heads, len(language_model.layers))
        set_duo_attention(
            language_model,
            True,
            retrieval_heads=heads,
            sink_size=duo_args.sink_size,
            recent_size=duo_args.recent_size,
            sparsity=duo_args.sparsity,
            gates_path=duo_args.gates,
        )
        counts = [layer.self_attn.num_ret_heads for layer in language_model.layers]
        n_kv = language_model.layers[0].self_attn.n_kv_heads
        print(
            f"DuoAttention on: {sum(counts)}/{n_kv * len(counts)} KV heads are "
            f"retrieval heads, sink={duo_args.sink_size}, "
            f"recent={duo_args.recent_size}"
        )
        return model, processor

    dispatch.load = load_with_duo
    sys.argv = [sys.argv[0], *generate_args]
    dispatch.main()


if __name__ == "__main__":
    main()
