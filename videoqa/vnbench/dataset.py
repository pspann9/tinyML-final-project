"""VNBench (VideoNIAH) needle-in-a-haystack questions.

Paper: https://arxiv.org/abs/2406.09367
Annotations: https://huggingface.co/datasets/videoniah/VNBench (VNBench-main-4try.json)
Videos: VNBench-data.zip from https://github.com/CASIA-IVA-Lab/VideoNIAH,
unzipped into data/vnbench/ (files at data/vnbench/VNBench_new/*.mp4).

VNBench has 150 haystack videos (50 each from MSRVTT, NExT-QA and
ActivityNet), and each one is reused for all 9 tasks. We split by haystack:
  train: MSRVTT + ActivityNet haystacks (100 videos x 9 tasks = 900 questions)
  test:  NExT-QA haystacks (50 videos). These are all NExT-QA *test* videos,
         so they never appear in NExT-QA training either.

Each question appears 4 times ("try" 0-3) with the options rotated. The
official score counts a question only if all 4 tries are right.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VNBENCH_DIR = ROOT / "data" / "vnbench"
ANNOTATIONS = VNBENCH_DIR / "VNBench-main-4try.json"
VIDEO_DIR = VNBENCH_DIR / "VNBench_new"

RETRIEVAL = ("ret_edit1", "ret_insert1", "ret_insert2")
ORDERING = ("ord_edit1", "ord_insert1", "ord_insert2")
COUNTING = ("cnt_edit1", "cnt_edit2", "cnt_insert1")
LETTERS = "ABCD"


def haystack_id(video_id):
    """'4954732488_ret_edit1' -> '4954732488' (the source video it was built on)."""
    return re.sub(r"_(ret|ord|cnt)_(edit|insert)\d$", "", video_id)


def haystack_split(video_id):
    # NExT-QA ids are all digits; MSRVTT ids start with "video", ActivityNet with "v_".
    return "test" if haystack_id(video_id).isdigit() else "train"


def load_vnbench(split="test", tasks=RETRIEVAL, tries=(0,), path=ANNOTATIONS, video_dir=VIDEO_DIR):
    """Questions as rows in the shared videoqa format:
    id, type, try, video_path, question, options, answer (letter),
    needle_time (seconds), depth (first needle time / video length).
    split is "train", "test" or None (both)."""
    rows = []
    for row in json.loads(Path(path).read_text()):
        video_id = Path(row["video"]).stem
        if split is not None and haystack_split(video_id) != split:
            continue
        if tasks is not None and row["type"] not in tasks:
            continue
        if tries is not None and row["try"] not in tries:
            continue
        rows.append(
            {
                "id": video_id,  # one video per question, shared by its 4 tries
                "type": row["type"],
                "try": row["try"],
                "video_path": Path(video_dir) / Path(row["video"]).name,
                "question": row["question"],
                "options": [str(o) for o in row["options"]],
                "answer": row["gt_option"],
                "needle_time": row["needle_time"],
                "depth": row["needle_time"][0] / row["length"],
            }
        )
    return rows
