"""Split original videos before making overlapping 30-frame windows."""
import argparse
import numpy as np
from common import DATA, CLASSES, LABELS, read_motion, sequences, write_json
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--variant", choices=["baseline","normalized"],default="baseline")
    args=p.parse_args()
    rng=np.random.default_rng(42)
    dest=DATA/"dataset"/args.variant
    dest.mkdir(parents=True,exist_ok=True)
    records={"train":[],"val":[]}
    arrays={"train":([],[]),"val":([],[])}
    for label in CLASSES:
        files=sorted((DATA/"raw_keypoints"/label).glob("*.npz"))
        if len(files)<2: raise SystemExit(f"Need at least 2 training/validation videos per class: {label}")
        rng.shuffle(files)
        n=max(1,round(len(files)*0.2)); n=min(n,len(files)-1)
        for split,paths in [("val",files[:n]),("train",files[n:])]:
            for f in paths:
                x=sequences(read_motion(f),args.variant)
                start=len(arrays[split][0])
                arrays[split][0].extend(x); arrays[split][1].extend([LABELS[label]]*len(x))
                records[split].append({"file":str(f.relative_to(DATA)),"label":LABELS[label],"start":start,"end":start+len(x)})
    for split,(x,y) in arrays.items():
        np.save(dest/f"X_{split}.npy",np.asarray(x,dtype=np.float32))
        np.save(dest/f"y_{split}.npy",np.asarray(y,dtype=np.int64))
        print(split,np.asarray(x).shape,"videos",len(records[split]))
    write_json(dest/"labels.json",LABELS); write_json(dest/"split.json",records)
if __name__=="__main__": main()
