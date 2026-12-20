"""Independent test evaluation. Run only after selecting variant using validation."""
import argparse
import numpy as np
import torch
from common import ROOT,DATA,RESULTS,CLASSES,read_motion,sequences,write_json,VIDEO_EXT
from p3_train_mlp import ActionMLP
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay,classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def make_video(source,out,record):
    import cv2
    cap=cv2.VideoCapture(str(source))
    if not cap.isOpened(): raise ValueError(f"Cannot read {source}")
    fps=cap.get(cv2.CAP_PROP_FPS) or 30
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out.parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
    if not writer.isOpened():
        cap.release(); raise ValueError(f"Cannot write {out}")
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            fs=max(0.5,min(w,h)/850); step=max(23,int(34*fs))
            cv2.rectangle(frame,(0,0),(w,step*4),(20,20,20),-1)
            color=(90,230,120) if record["true"]==record["pred"] else (70,90,255)
            for i,line in enumerate([f"TRUE: {record['true']}",f"PRED: {record['pred']}  ({record['confidence']:.1%})","Whole-clip prediction"]):
                cv2.putText(frame,line,(12,(i+1)*step),cv2.FONT_HERSHEY_SIMPLEX,fs,color if i==1 else (255,255,255),max(1,int(2*fs)),cv2.LINE_AA)
            writer.write(frame)
    finally:
        cap.release(); writer.release()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--variant",choices=["baseline","normalized","dropout"],required=True)
    p.add_argument("--demo",action="store_true")
    args=p.parse_args()
    cp=ROOT/"checkpoints"/args.variant/"best_mlp.pth"
    model=ActionMLP(dropout=0.3 if args.variant=="dropout" else 0.0); model.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True)); model.eval()
    out=RESULTS/"test"/args.variant; out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for label in CLASSES:
        files=sorted((DATA/"test_keypoints"/label).glob("*.npz"))
        if not files: raise SystemExit(f"No independent test keypoints: {label}")
        for f in files:
            x=sequences(read_motion(f),"baseline" if args.variant=="dropout" else args.variant)
            with torch.no_grad(): prob=model(torch.from_numpy(x)).softmax(1).mean(0).numpy()
            row={"file":f.name,"true":label,"pred":CLASSES[int(prob.argmax())],"confidence":float(prob.max()),"windows":len(x)}
            rows.append(row); print(row)
            if args.demo:
                vids=[v for v in (DATA/"test_videos"/label).glob("*") if v.stem==f.stem and v.suffix.lower() in VIDEO_EXT]
                if len(vids)!=1: raise ValueError(f"Need one matching original video: {f.stem}")
                make_video(vids[0],out/"demo_clips"/(label+"_"+f.stem+".mp4"),row)
    y=[r["true"] for r in rows]; pred=[r["pred"] for r in rows]
    cm=confusion_matrix(y,pred,labels=CLASSES)
    ConfusionMatrixDisplay(cm,display_labels=CLASSES).plot(cmap="Blues"); plt.title("Independent test: per video")
    plt.tight_layout(); plt.savefig(out/"confusion.png",dpi=160); plt.close()
    write_json(out/"test_results.json",{"clip_accuracy":float(np.mean(np.array(y)==pred)),"report":classification_report(y,pred,labels=CLASSES,output_dict=True,zero_division=0),"clips":rows})
    print("Test results:",out)
if __name__=="__main__": main()
