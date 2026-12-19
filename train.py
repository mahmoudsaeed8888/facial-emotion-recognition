"""
Train the EmotionCNN on FER2013.

Pipeline:
  1. Load all 48x48 grayscale images from data/train and data/test into memory.
  2. Split train -> 90% train / 10% validation (stratified, so every emotion is in both).
  3. Train with data augmentation, AdamW optimizer, OneCycle learning-rate schedule,
     and label smoothing.
  4. Keep the weights with the best validation accuracy -> outputs/best_model.pth
  5. Evaluate on the untouched test set (evaluate.py) and save plots/reports to outputs/.

Run:  python train.py            (optional: --epochs 60 --batch-size 128)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from model import EMOTIONS, IMG_SIZE, EmotionCNN

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")


# ---------------------------------------------------------------- data
def load_split(split):
    """Read every image of data/<split>/<emotion>/*.jpg into a uint8 array + label array."""
    images, labels = [], []
    for label, emotion in enumerate(EMOTIONS):
        for f in sorted((DATA_DIR / split / emotion).glob("*")):
            img = Image.open(f).convert("L").resize((IMG_SIZE, IMG_SIZE))
            images.append(np.asarray(img, dtype=np.uint8))
            labels.append(label)
    return np.stack(images), np.array(labels)


# Augmentation = random small changes so the model sees "new" faces every epoch (reduces overfitting)
train_tf = v2.Compose([    # بيجمع التغيرات كلها 
    v2.RandomHorizontalFlip(),    # بيقلب الصورة يمين/شمال (مرايا)
    v2.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),   #يحرّك الصورة شوية: يلفّها حبة 
    v2.ColorJitter(brightness=0.3, contrast=0.3),                # بيخلي الصورة أفتح أو أغمق
    v2.RandomErasing(p=0.25, scale=(0.02, 0.12)),                 # بيمسح مربع صغير من الصورة
])


def normalize(x): # بتاخد القيم اللي بين 0 و 1 وتحوّلها لـ -1 و 1. عشان التدريب يبقا اسرع واسهل
    return (x - 0.5) / 0.5


def to_tensor(arr):
    """uint8 (N,48,48) -> float tensor (N,1,48,48) scaled to [-1, 1]."""
    return normalize(torch.from_numpy(arr).float().unsqueeze(1) / 255.0)
     # unsqueeze(1) => بيضيف رقن 1 على الدايمنشن عشان احنا هنشتغل على اتشانل واحده 


class FERDataset(Dataset):   #الكلاس ده بيجهّز الداتا عشان الموديل ياخدها على باتشز 
    def __init__(self, images, labels, augment=False):
        self.x = torch.from_numpy(images).float().unsqueeze(1) / 255.0   # kept in [0, 1]   # photo 
        self.y = torch.from_numpy(labels).long()   # label
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i]
        if self.augment:  # الاوجمنتيشن اتطبق ولا لا 
            x = train_tf(x)          # augmentation works on [0, 1] images
        return normalize(x), self.y[i]


# ---------------------------------------------------------------- train / eval loops
def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None):   # criterion : loss function(CrossEntropy) , optimizer=None يبقا هنقيم مش هندرب 
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0  # مجموع اللوس على كل الصور 
    correct = 0  # عدد التوقعات الصح 
    n = 0  # عدد الصور 
    with torch.set_grad_enabled(training): # training = true , pytorch start training and calculate gradient 
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)  # الاوتبوت اللي الموديل طلعه 
            loss = criterion(logits, y) # CrossEntropyLoss
            if training:
                optimizer.zero_grad(set_to_none=True)  # Zero_grad = امسح الgradient القديم 
                loss.backward()        # backpropagation: compute gradients
                optimizer.step()       # update the weights (AdamW)
                scheduler.step()       # update the learning rate (OnecycleLR)
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def main():
    p = argparse.ArgumentParser()  # library in python
    # add_argument => مكتبه ف بايثون بتساعدنا نقرأ الأوامر 

    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=42) # بنثبت العشوائيه 
    args = p.parse_args()

    torch.manual_seed(args.seed)   # بيثبّت العشوائية بتاعة PyTorch
    np.random.seed(args.seed) # بيثبّت العشوائية بتاعة numpy
    OUT_DIR.mkdir(exist_ok=True) # بيعمل فولدر يخزن فيه النتايج ولو موجود عادي متديش ايرور 

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") #بيشوف هيشتغل على ال cpu ولا لا 
    torch.backends.cudnn.benchmark = True   # try many algorithm and pick the fastest 

    print("Loading images ...")
    x_all, y_all = load_split("train")
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_all, y_all, test_size=0.1, stratify=y_all, random_state=args.seed) # بيحافظ على نسبة كل إحساس في train , test 
    print(f"train={len(y_tr)}  val={len(y_val)}")

    train_loader = DataLoader(FERDataset(x_tr, y_tr, augment=True), batch_size=args.batch_size,
                              shuffle=True, pin_memory=True, drop_last=True,
                              num_workers=4, persistent_workers=True)   # 4 CPU workers do augmentation
# pin_memory =بيحط  الباتش في الميموري 
# drop_last  = بيعمل دروب لاخر باتش لو اصغر من 128
# num_worker = عدد البروسيس 
    
    val_loader = DataLoader(FERDataset(x_val, y_val), batch_size=256, pin_memory=True)

    model = EmotionCNN().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader))

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer, scheduler)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        for k, v in zip(history, (tr_loss, tr_acc, val_loss, val_acc)):
            history[k].append(v)
        mark = ""
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), OUT_DIR / "best_model.pth")
            mark = "  <- best, saved"
        print(f"Epoch {epoch:3d}/{args.epochs} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {val_loss:.3f} acc {val_acc:.3f} | {time.time() - t0:.0f}s{mark}", flush=True)

    (OUT_DIR / "history.json").write_text(json.dumps(history, indent=1))  # بيحفظ الـ history في ملف JSON
    print(f"Best validation accuracy: {best_acc:.4f}")

    # Final evaluation on the test set + plots
    import evaluate
    evaluate.main()  # بيشغّل فايل evaluate.py اللي بيقيّم الموديل المحفوظ


if __name__ == "__main__":
    main()
