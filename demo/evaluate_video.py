"""Run the VNBench-style 7B 4-bit evaluation on the bundled fruit demo.

From the repository root on an Apple Silicon Mac with the project dependencies:
    python -m demo.evaluate_video

Uses ~/models/llava-onevision-qwen2-7b-ov-4bit by default. Set TINYML_7B_MODEL
to the checkpoint directory if it is stored elsewhere.
"""

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "demo/6.5940 Demo.mp4"
MODEL = Path.home() / "models/llava-onevision-qwen2-7b-ov-4bit"
OUTPUT_DIR = ROOT / "results/demo"
GATES = (
    ROOT / "mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs"
    / "7b_vnbench_f32_lam0.5/gates.npy"
)
OPTIONS = ["Orange", "Banana", "Apple", "Pear"]
QUESTIONS = (
    ("ret_first", "first", 1.5, "B"),
    ("ret_middle", "middle", 16.0, "C"),
    ("ret_last", "last", 33.0, "A"),
)
SETTINGS = (("full", None), ("videogates_r25", 0.75),
            ("videogates_r50", 0.5), ("videogates_r75", 0.25))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    model_path = Path(os.environ.get("TINYML_7B_MODEL", str(MODEL))).expanduser().resolve()
    config_path = model_path / "config.json"
    if not config_path.is_file():
        parser.error(f"missing {config_path}; set TINYML_7B_MODEL to the checkpoint directory")
    config = json.loads(config_path.read_text())
    quantization = config.get("quantization") or config.get("quantization_config") or {}
    if (config.get("model_type") != "llava_onevision"
            or config.get("text_config", {}).get("hidden_size") != 3584
            or quantization.get("bits") != 4):
        parser.error(f"expected a 4-bit LLaVA-OneVision Qwen2 7B checkpoint at {model_path}")
    for path in (VIDEO, GATES):
        if not path.is_file():
            parser.error(f"missing repository file {path}")

    from videoqa.evaluate import report
    from videoqa.frames import video_info
    from videoqa.inference import (
        DEFAULT_FRAMES, answer, load, mx, sample_frames, set_duo_attention,
    )

    frame_count = DEFAULT_FRAMES["vnbench"]
    total, fps = video_info(VIDEO)
    duration = total / fps
    print(f"{VIDEO.name} | {duration:.2f}s | {frame_count} evenly sampled frames", flush=True)
    print(f"Model: {model_path}", flush=True)
    mx.set_cache_limit(1 << 30)
    model, processor = load(str(model_path))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, sparsity in SETTINGS:
        set_duo_attention(model.language_model, sparsity is not None,
                          sparsity=sparsity, gates_path=GATES)
        path = OUTPUT_DIR / f"{name}_f{frame_count}.jsonl"
        print(f"\n{name}", flush=True)
        rows = []
        for index, (task, position, timestamp, expected) in enumerate(QUESTIONS, 1):
            question = (f"Which fruit is shown in the {position} fruit clip? "
                        "Ignore the intervening distractor clips.")
            start = time.perf_counter()
            frames = sample_frames(VIDEO, frame_count)
            pred, logits, kv_bytes, tokens = answer(
                model, processor, frames, {"question": question, "options": OPTIONS}
            )
            seconds = round(time.perf_counter() - start, 2)
            rows.append({
                "id": task, "type": task, "try": 0, "depth": timestamp / duration,
                "frames": frame_count, "tokens": tokens, "gt": expected, "pred": pred,
                "logits": logits, "kv_bytes": kv_bytes, "seconds": seconds,
            })
            predicted_fruit = OPTIONS[ord(pred) - ord("A")]
            expected_fruit = OPTIONS[ord(expected) - ord("A")]
            print(f"[{index}/{len(QUESTIONS)}] {position}: {predicted_fruit} / {expected_fruit} "
                  f"| {tokens} tokens | {kv_bytes / 2**20:.1f} MiB KV | {seconds:.2f}s",
                  flush=True)

        temporary = path.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(row) + "\n" for row in rows))
        temporary.replace(path)
        print(report(rows), flush=True)
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
