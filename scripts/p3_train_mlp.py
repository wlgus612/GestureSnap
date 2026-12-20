"""Original ActionMLP architecture and hyperparameters, with result logging."""
import argparse
import csv
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from common import ROOT, DATA, RESULTS, CLASSES, write_json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

BATCH_SIZE, EPOCHS, LEARNING_RATE = 16,30,0.001
class ActionMLP(nn.Module):
    def __init__(self,input_size=30*99,num_classes=3,dropout=0.0):
        super().__init__()
        self.network=nn.Sequential(nn.Flatten(),nn.Linear(input_size,128),nn.Sequential(nn.ReLU(),nn.Dropout(dropout)),
                                   nn.Linear(128,64),nn.Sequential(nn.ReLU(),nn.Dropout(dropout)),nn.Linear(64,num_classes))
    def forward(self,x): return self.network(x)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--variant",choices=["baseline","normalized","dropout"],default="baseline")
    args=p.parse_args()
    torch.manual_seed(42)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d=DATA/"dataset"/("baseline" if args.variant=="dropout" else args.variant)
    out=RESULTS/args.variant; out.mkdir(parents=True,exist_ok=True)
    cp=ROOT/"checkpoints"/args.variant; cp.mkdir(parents=True,exist_ok=True)
    loaders={}
    for split in ["train","val"]:
        x=torch.from_numpy(np.load(d/f"X_{split}.npy"))
        y=torch.from_numpy(np.load(d/f"y_{split}.npy"))
        loaders[split]=DataLoader(TensorDataset(x,y),batch_size=BATCH_SIZE,shuffle=split=="train")
    model=ActionMLP(dropout=0.3 if args.variant=="dropout" else 0.0).to(device)
    loss_fn=nn.CrossEntropyLoss()
    opt=torch.optim.Adam(model.parameters(),lr=LEARNING_RATE)
    best=-1; history=[]
    for epoch in range(EPOCHS):
        rec={"epoch":epoch+1}
        for split,loader in loaders.items():
            training=split=="train"; model.train(training); loss_total=correct=n=0
            with torch.set_grad_enabled(training):
                for x,y in loader:
                    x,y=x.to(device),y.to(device)
                    if training: opt.zero_grad()
                    logits=model(x); loss=loss_fn(logits,y)
                    if training: loss.backward(); opt.step()
                    loss_total+=loss.item()*len(y); correct+=(logits.argmax(1)==y).sum().item(); n+=len(y)
            rec[split+"_loss"]=loss_total/n; rec[split+"_acc"]=correct/n
        history.append(rec)
        print(rec,flush=True)
        if rec["val_acc"]>best:
            best=rec["val_acc"]; torch.save(model.state_dict(),cp/"best_mlp.pth")
    with (out/"training.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=history[0].keys()); w.writeheader(); w.writerows(history)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for split in loaders:
        for ax,key in zip(axes,["loss","acc"]):
            ax.plot([r["epoch"] for r in history],[r[split+"_"+key] for r in history],label=split)
            ax.set_xlabel("Epoch"); ax.set_title(key); ax.legend()
    fig.tight_layout(); fig.savefig(out/"training.png",dpi=160); plt.close(fig)
    model.load_state_dict(torch.load(cp/"best_mlp.pth",map_location=device,weights_only=True)); model.eval()
    with torch.no_grad():
        probs=torch.cat([model(x.to(device)).softmax(1).cpu() for x,_ in loaders["val"]]).numpy()
    records=json.loads((d/"split.json").read_text())["val"]
    rows=[]
    for r in records:
        mean=probs[r["start"]:r["end"]].mean(0)
        rows.append(dict(file=r["file"],true=CLASSES[r["label"]],pred=CLASSES[int(mean.argmax())],confidence=float(mean.max())))
    y=[CLASSES.index(r["true"]) for r in rows]; pred=[CLASSES.index(r["pred"]) for r in rows]
    cm=confusion_matrix(y,pred,labels=range(3))
    ConfusionMatrixDisplay(cm,display_labels=CLASSES).plot(cmap="Blues"); plt.title("Validation: per video")
    plt.tight_layout(); plt.savefig(out/"val_confusion.png",dpi=160); plt.close()
    write_json(out/"validation.json",{"best_window_accuracy":best,"clip_accuracy":float(np.mean(np.array(y)==pred)),"clips":rows})
    print("Validation results:",out)
if __name__=="__main__": main()
