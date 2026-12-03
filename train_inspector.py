"""Train a simple labelled-image classifier for a first inspection baseline.
Expected folders: data/inspection/<class_name>/*.jpg|png
Example classes: good, scratch, dent, crack, spot.
Keep a separate held-out test set for honest evaluation before using predictions.
"""
from pathlib import Path
import random, json
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix

BASE=Path(__file__).resolve().parent
DATA=BASE/"data"/"inspection"
MODEL=BASE/"models"/"inspector.pth"
LABELS=BASE/"models"/"inspector_labels.json"

class SmallCNN(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1,1)))
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(64,n))
    def forward(self,x): return self.head(self.features(x))

def main():
    if not DATA.exists(): raise SystemExit("Missing data/inspection folder.")
    tfm=transforms.Compose([transforms.Resize((128,128)),transforms.ToTensor()])
    ds=datasets.ImageFolder(str(DATA),transform=tfm)
    if len(ds)<10: raise SystemExit("Add at least 10 labelled images (more is better) across class subfolders before training.")
    labels=ds.classes
    if len(labels)<2: raise SystemExit("Need at least two class folders.")
    n_val=max(1,int(.2*len(ds))); n_train=len(ds)-n_val
    train_ds,val_ds=random_split(ds,[n_train,n_val],generator=torch.Generator().manual_seed(42))
    train=DataLoader(train_ds,batch_size=16,shuffle=True)
    val=DataLoader(val_ds,batch_size=16)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=SmallCNN(len(labels)).to(device); opt=torch.optim.Adam(model.parameters(),lr=1e-3); loss_fn=nn.CrossEntropyLoss()
    for epoch in range(15):
        model.train(); total=0
        for x,y in train:
            x,y=x.to(device),y.to(device); opt.zero_grad(); loss=loss_fn(model(x),y); loss.backward(); opt.step(); total+=loss.item()
        print(f"Epoch {epoch+1}/15 loss={total/max(1,len(train)):.4f}")
    model.eval(); yt=[]; yp=[]
    with torch.no_grad():
        for x,y in val:
            pred=model(x.to(device)).argmax(1).cpu().tolist(); yp.extend(pred); yt.extend(y.tolist())
    print("Validation report (small random split; not a substitute for a separate test set):")
    print(classification_report(yt,yp,labels=list(range(len(labels))),target_names=labels,zero_division=0))
    print("Confusion matrix:\n",confusion_matrix(yt,yp,labels=list(range(len(labels)))))
    MODEL.parent.mkdir(parents=True,exist_ok=True); torch.save(model.state_dict(),MODEL)
    LABELS.write_text(json.dumps(labels,indent=2),encoding="utf-8")
    print(f"Saved model: {MODEL}\nSaved labels: {LABELS}")
if __name__=="__main__": main()
