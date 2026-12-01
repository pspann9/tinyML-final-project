"""NExT-QA multiple-choice video QA (5 options per question).

Repo: https://github.com/doc-doc/NExT-QA
Annotations: dataset/nextqa/{train,val,test}.csv and map_vid_vidorID.json
from that repo, saved in data/nextqa/.
Videos: NExTVideo zip (Google Drive link in the repo README), unzipped into
data/nextqa/ so the files sit at data/nextqa/NExTVideo/<folder>/<video>.mp4.

Splits are the official ones (different videos in each):
  train 34,132 questions / 3,870 videos
  val    4,996 questions /   570 videos
  test   8,564 questions / 1,000 videos
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NEXTQA_DIR = ROOT / "data" / "nextqa"
VIDEO_DIR = NEXTQA_DIR / "NExTVideo"
LETTERS = "ABCDE"

# Question type codes from the NExT-QA paper.
TYPES = {
    "CW": "causal_why", "CH": "causal_how",
    "TN": "temporal_next", "TC": "temporal_current", "TP": "temporal_previous",
    "DC": "descriptive_count", "DL": "descriptive_location", "DO": "descriptive_other",
}  # fmt: skip


def load_nextqa(split="test", data_dir=NEXTQA_DIR, video_dir=VIDEO_DIR):
    """Questions as rows in the shared videoqa format:
    id, type, try, video_path, question, options, answer (letter),
    needle_time (always empty), depth (always None)."""
    data_dir = Path(data_dir)
    folders = json.loads((data_dir / "map_vid_vidorID.json").read_text())
    rows = []
    with open(data_dir / f"{split}.csv", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "id": f"{row['video']}_{row['qid']}",
                    "type": TYPES.get(row["type"], row["type"]),
                    "try": 0,
                    "video_path": Path(video_dir) / f"{folders[row['video']]}.mp4",
                    "question": row["question"].strip().capitalize() + "?",
                    "options": [row[f"a{i}"] for i in range(5)],
                    "answer": LETTERS[int(row["answer"])],
                    "needle_time": [],
                    "depth": None,
                }
            )
    return rows
