import json

import numpy as np
import pytest

from videoqa.evaluate import by_depth, four_try_accuracy
import videoqa.frames as frames_mod
from videoqa.frames import frame_indices, sample_frames
from videoqa.nextqa.dataset import load_nextqa
from videoqa.vnbench.dataset import ANNOTATIONS, haystack_split, load_vnbench

# 100 s video at 10 fps: 1000 frames. 8 even samples are ~143 frames apart.


def test_skipped_needle_is_forced_into_the_samples():
    plain = frame_indices(1000, 10.0, 8)
    needle = frame_indices(1000, 10.0, 8, needle_times=[20])  # frames 200-209
    assert not any(200 <= i <= 209 for i in plain)
    assert any(200 <= i <= 209 for i in needle)
    assert len(needle) == 8 and list(needle) == sorted(needle)
    # only one frame moved
    assert len(set(plain) - set(needle)) == 1


def test_needle_already_sampled_changes_nothing():
    plain = frame_indices(1000, 10.0, 8)
    t = plain[3] // 10  # the second that sampled frame falls in
    assert list(frame_indices(1000, 10.0, 8, needle_times=[t])) == list(plain)


def test_back_to_back_needles_get_separate_frames():
    indices = frame_indices(1000, 10.0, 8, needle_times=[35, 36])
    assert any(350 <= i <= 359 for i in indices)
    assert any(360 <= i <= 369 for i in indices)


def test_header_overstating_frame_count_still_samples(tmp_path, monkeypatch):
    # Some NExT-QA headers claim a few more frames than the file has.
    import cv2

    path = tmp_path / "short.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 32))
    for i in range(40):  # frame i is filled with brightness 5 * i
        out.write(np.full((32, 32, 3), 5 * i, np.uint8))
    out.release()
    real_total, fps = frames_mod.video_info(path)
    monkeypatch.setattr(frames_mod, "video_info", lambda p: (real_total + 5, fps))

    frames = sample_frames(path, 8)
    assert frames.shape[0] == 8
    assert abs(int(frames[-1].mean()) - 5 * (real_total - 1)) <= 3  # last real frame


def test_load_vnbench_filters_and_splits_by_haystack(tmp_path):
    row = dict(question="q", options=["w", "x", "y", "z"], needle_time=[5], gt="x",
               gt_option="B", length=20.0, type="ret_edit1")  # fmt: skip
    rows = [dict(row, video="./VNBench/4954732488_ret_edit1.mp4", **{"try": t}) for t in range(4)]
    rows.append(dict(row, video="./VNBench/video7014_ret_edit1.mp4", **{"try": 0}))
    rows.append(dict(row, video="./VNBench/v_Yg03_cnt_edit1.mp4", type="cnt_edit1", **{"try": 0}))
    path = tmp_path / "ann.json"
    path.write_text(json.dumps(rows))

    test = load_vnbench("test", path=path, video_dir=tmp_path)
    assert len(test) == 1
    r = test[0]
    assert r["id"] == "4954732488_ret_edit1" and r["answer"] == "B" and r["depth"] == 0.25
    assert r["video_path"] == tmp_path / "4954732488_ret_edit1.mp4"
    assert len(load_vnbench("test", tries=None, path=path, video_dir=tmp_path)) == 4
    assert [r["id"] for r in load_vnbench("train", tasks=None, path=path)] == [
        "video7014_ret_edit1", "v_Yg03_cnt_edit1"]  # fmt: skip


def test_haystack_split_by_source():
    assert haystack_split("4954732488_ord_insert2") == "test"  # NExT-QA
    assert haystack_split("video7014_ret_insert1") == "train"  # MSRVTT
    assert haystack_split("v_Yg03CCu9GMo_cnt_edit2") == "train"  # ActivityNet


@pytest.mark.skipif(not ANNOTATIONS.exists(), reason="needs data/vnbench (scripts/get_data.sh)")
def test_vnbench_splits_on_real_annotations():
    train = load_vnbench("train", tasks=None)
    test = load_vnbench("test")
    assert len(train) == 900 and len(test) == 150
    train_hay = {r["id"].split("_")[0] for r in train}
    assert not train_hay & {r["id"].split("_")[0] for r in test}


def test_load_nextqa(tmp_path):
    (tmp_path / "map_vid_vidorID.json").write_text(json.dumps({"123": "0001/123"}))
    (tmp_path / "test.csv").write_text(
        "video,frame_count,width,height,question,answer,qid,type,a0,a1,a2,a3,a4\n"
        "123,100,640,480,why did the boy run,3,7,CW,a,b,c,d,e\n"
    )
    (r,) = load_nextqa("test", data_dir=tmp_path, video_dir=tmp_path)
    assert r["id"] == "123_7" and r["type"] == "causal_why"
    assert r["question"] == "Why did the boy run?" and r["answer"] == "D"
    assert r["options"] == list("abcde") and r["needle_time"] == []
    assert r["video_path"] == tmp_path / "0001" / "123.mp4"


def test_four_try_accuracy_needs_all_four_right():
    rows = [dict(id="a", pred="A", gt="A")] * 4
    rows += [dict(id="b", pred="A", gt="A")] * 3 + [dict(id="b", pred="C", gt="A")]
    rows += [dict(id="c", pred="A", gt="A")]  # only 1 try: left out
    assert four_try_accuracy(rows) == (0.5, 2)


def test_by_depth_bins():
    rows = [dict(depth=0.05, pred="A", gt="A"), dict(depth=0.9, pred="B", gt="A")]
    bins = {name: (acc, n) for name, acc, n in by_depth(rows)}
    assert bins["0.0-0.2"] == (1.0, 1) and bins["0.8-1.0"] == (0.0, 1)


@pytest.mark.slow
def test_answer_on_real_video(onevision):
    from pathlib import Path

    from mlx_vlm.models.qwen2.duoattention.head_selection import set_duo_attention
    from videoqa.frames import sample_frames
    from videoqa.inference import answer

    model, processor = onevision
    video = Path(__file__).resolve().parents[1] / "data" / "video" / "test" / "video.mp4"
    frames = sample_frames(video, 8)
    assert frames.shape[0] == 8 and frames.dtype == np.uint8
    row = dict(question="What is the child doing?",
               options=["Swimming", "Reading a book", "Cooking", "Running"])  # fmt: skip

    lm = model.language_model
    try:
        set_duo_attention(lm, False)
        pred, logits, full_kv, tokens = answer(model, processor, frames, row)
        assert pred == "B" and len(logits) == 4 and tokens > 1500
        set_duo_attention(lm, True, retrieval_heads=[[]] * len(lm.layers))
        _, _, streaming_kv, _ = answer(model, processor, frames, row)
        assert streaming_kv < full_kv / 3  # 320-token window vs ~1600 tokens
    finally:
        set_duo_attention(lm, False)
