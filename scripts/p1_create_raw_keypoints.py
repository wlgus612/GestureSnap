"""Batch extension of the supplied p1: extract world landmarks for each video."""
import argparse
import cv2
import mediapipe as mp
import numpy as np
from common import DATA, CLASSES, VIDEO_EXT, write_json

def extract(path, output):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {path}")
    frames, detected, rows = 0, 0, []
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    try:
        with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2,
                smooth_landmarks=True, enable_segmentation=False,
                min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
            while True:
                ok, frame = cap.read()
                if not ok: break
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if result.pose_world_landmarks:
                    detected += 1
                    for i,lm in enumerate(result.pose_world_landmarks.landmark):
                        rows.append([frames,i,lm.x,-lm.y,lm.z,lm.visibility])
                frames += 1
    finally:
        cap.release()
    if detected < 30:
        raise ValueError(f"{path.name}: only {detected} detected frames (need >=30)")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, data=np.asarray(rows,dtype=np.float32),
                        fps=fps, total_frames=frames)
    return {"video":path.name,"keypoints":str(output.relative_to(DATA)),
            "frames":frames,"detected":detected,"fps":fps}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["train","test","all"],default="all")
    args=p.parse_args()
    groups=[("raw_videos","raw_keypoints"),("test_videos","test_keypoints")]
    if args.split!="all": groups=[groups[args.split=="test"]]
    for source,target in groups:
        logs=[]
        for label in CLASSES:
            d=DATA/source/label
            videos=sorted(x for x in d.glob("*") if x.is_file() and x.suffix.lower() in VIDEO_EXT)
            if not videos:
                raise SystemExit(f"No videos in {d}")
            if len({x.stem for x in videos}) != len(videos):
                raise SystemExit(f"Duplicate file stems in {d}")
            for v in videos:
                out=DATA/target/label/(v.stem+".npz")
                rec=extract(v,out)
                logs.append(dict(rec,label=label))
                print(f"{label}/{v.name}: {rec['detected']}/{rec['frames']} detected",flush=True)
        write_json(DATA/target/"extraction_log.json",logs)
if __name__=="__main__": main()
