"""Run a few real video gate-training steps on the longest training prompts and
report peak memory and seconds per step, without keeping anything.

  mlx_vlm/.venv/bin/python scripts/jobs/probe_train_memory.py vnbench 32 4 [model]

Prints one line starting with RESULT; peak is MLX's peak memory in use (the
1 GiB freed-buffer cache cap matches videoqa/train_gates.py).
"""

import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mlx.core as mx  # noqa: E402

from videoqa import train_gates as tg  # noqa: E402
from videoqa.inference import MODEL_ID  # noqa: E402
from mlx_vlm.models.qwen2.duoattention import train as T  # noqa: E402

dataset, frames, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
model_id = sys.argv[4] if len(sys.argv) > 4 else MODEL_ID
rows = tg.training_rows(dataset)
rows = sorted(rows, key=lambda r: len(tg.build_question(r)), reverse=True)[:steps]

inner = tg.video_samples(rows, frames)
times, toks = [], []


def make(model, processor):
    s = inner(model, processor)

    def sample(step):
        times.append(time.time())
        ids, e, n = s(step)
        toks.append((ids.shape[1], n))
        return ids, e, n

    return sample


name = f"_memprobe_{dataset}_f{frames}"
mx.set_cache_limit(1 << 30)
mx.reset_peak_memory()
T.train_gates(num_steps=steps, reg_weight=0.5, run_name=name, make_samples=make, save_every=10**9, model_id=model_id)
times.append(time.time())
shutil.rmtree(T.RUNS_DIR / name)
dt = [b - a for a, b in zip(times[1:-1], times[2:])]  # skip the first step (warmup)
print(f"RESULT {dataset} f{frames}: tokens(total,distilled)={toks} "
      f"peak={mx.get_peak_memory() / 2**30:.2f} GiB sec/step={sum(dt) / max(len(dt), 1):.1f}")
