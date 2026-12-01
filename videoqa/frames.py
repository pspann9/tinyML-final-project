"""Read evenly spaced frames from a video, making sure every needle is seen."""

import cv2
import numpy as np


def frame_indices(total, fps, num_frames, needle_times=()):
    """Evenly spaced frame indices. Each needle is shown for 1 second starting
    at its time; if no sampled frame lands inside that second, the nearest
    one is moved into it, so the model always gets to see every needle."""
    indices = np.linspace(0, total - 1, num_frames).round().astype(int)
    used = set()
    for t in needle_times:
        first = min(int(t * fps), total - 1)
        last = max(first, min(int((t + 1) * fps), total) - 1)
        inside = [j for j, i in enumerate(indices) if first <= i <= last]
        if inside:
            used.add(inside[0])
            continue
        middle = (first + last) // 2
        j = next(j for j in np.argsort(np.abs(indices - middle)) if j not in used)
        indices[j] = middle
        used.add(j)
    return np.sort(indices)


class ShortVideo(ValueError):
    """The video ended before the wanted frames; `frames` is how many it has."""

    def __init__(self, path, frames):
        super().__init__(f"{path}: could only read {frames} frames")
        self.frames = frames


def read_frames(path, indices):
    """The given frames as an RGB uint8 array of shape (T, H, W, 3)."""
    cap = cv2.VideoCapture(str(path))
    wanted, frames, i = set(int(i) for i in indices), {}, 0
    while len(frames) < len(wanted) and cap.grab():  # read in order: exact frames
        if i in wanted:
            frames[i] = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    if len(frames) < len(wanted):
        raise ShortVideo(path, i)
    return np.stack([frames[int(i)] for i in indices])


def video_info(path):
    """(frame count from the header, fps)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    cap.release()
    return total, fps


def sample_frames(path, num_frames, needle_times=()):
    total, fps = video_info(path)
    try:
        return read_frames(path, frame_indices(total, fps, num_frames, needle_times))
    except ShortVideo as e:
        # Some headers overstate the frame count (183 NExT-QA train videos, by
        # 1-11 frames), so sample again over the frames that really exist.
        if e.frames == 0:
            raise
        return read_frames(path, frame_indices(e.frames, fps, num_frames, needle_times))
