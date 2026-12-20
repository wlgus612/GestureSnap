from pathlib import Path
import json
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CLASSES = ["cancel", "capture", "filter_change"]
LABELS = {s:i for i,s in enumerate(CLASSES)}
SEQ_LENGTH, STRIDE = 30, 15
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

def read_motion(path):
    with np.load(path, allow_pickle=False) as f:
        rows = f["data"]
    if rows.size == 0:
        raise ValueError(f"No detected landmarks: {path}")
    frames = np.unique(rows[:,0])
    motion = []
    for frame in frames:
        r = rows[rows[:,0] == frame]
        r = r[np.argsort(r[:,1])]
        if len(r) != 33 or not np.array_equal(r[:,1], np.arange(33)):
            continue
        motion.append(r[:,2:5])
    motion = np.asarray(motion, dtype=np.float32)
    if motion.ndim != 3 or not np.isfinite(motion).all():
        raise ValueError(f"Invalid keypoint data: {path}")
    return motion

def preprocess(motion, variant):
    if variant == "baseline":
        return motion
    if variant != "normalized":
        raise ValueError(variant)
    # MediaPipe world coordinates already have the hip midpoint origin;
    # explicitly center and normalize using a robust per-clip torso length.
    hips = (motion[:,23] + motion[:,24]) / 2
    shoulders = (motion[:,11] + motion[:,12]) / 2
    scale = np.median(np.linalg.norm(shoulders - hips, axis=1))
    if scale < 1e-5 or not np.isfinite(scale):
        raise ValueError("Invalid torso scale")
    return (motion - hips[:,None,:]) / scale

def sequences(motion, variant):
    m = preprocess(motion, variant)
    if len(m) < SEQ_LENGTH:
        raise ValueError(f"Only {len(m)} detected frames; need at least 30")
    return np.asarray([m[i:i+SEQ_LENGTH].reshape(30,99)
                       for i in range(0,len(m)-29,STRIDE)],dtype=np.float32)

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
