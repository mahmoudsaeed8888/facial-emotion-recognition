"""
Evaluate the trained model on the FER2013 test set (images the model never saw during training).

Saves to outputs/:
  training_curves.png      loss & accuracy per epoch (train vs validation)
  confusion_matrix.png     which emotions get confused with which
  classification_report.txt  precision / recall / F1 per emotion
  sample_predictions.png   a grid of test faces with true vs predicted label
  metrics.json             the headline numbers

Run:  python evaluate.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from model import EMOTIONS, EmotionCNN
from train import OUT_DIR, load_split, to_tensor


@torch.no_grad() # (توقع بس، مفيش تدريب).
def predict(model, x, device, batch=512):
    model.eval()
    probs = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch].to(device)
        p = model(xb).softmax(1) + model(torch.flip(xb, dims=[3])).softmax(1)
        probs.append((p / 2).cpu())
    return torch.cat(probs).numpy()
#توقع على الأصل + softmax ← احتمالات.
#توقع على المراية (flip على العرض) + softmax.
#بنجمعهم ونقسم على 2 (متوسط).


def plot_curves(history):  #الموديل اتعلم كويس ولا لأ؟
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = range(1, len(history["train_loss"]) + 1)
    for i, metric in enumerate(["loss", "acc"]):
        ax[i].plot(epochs, history[f"train_{metric}"], label="train")
        ax[i].plot(epochs, history[f"val_{metric}"], label="validation")
        ax[i].set_title("Loss" if metric == "loss" else "Accuracy")
        ax[i].set_xlabel("epoch")
        ax[i].grid(alpha=0.3)
        ax[i].legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "training_curves.png", dpi=120)
    plt.close(fig)


def plot_confusion(cm):  #الموديل بيغلط في أنهي مشاعر؟ , cm=confusion matrix
    cm_norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(EMOTIONS)), EMOTIONS, rotation=45, ha="right")
    ax.set_yticks(range(len(EMOTIONS)), EMOTIONS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalised)")
    for i in range(len(EMOTIONS)):
        for j in range(len(EMOTIONS)):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=120)
    plt.close(fig)


def plot_samples(images, y_true, y_pred, n=24, seed=0):
    idx = np.random.default_rng(seed).choice(len(images), n, replace=False)
    fig, axes = plt.subplots(3, 8, figsize=(16, 6.5))
    for ax, i in zip(axes.flat, idx):
        ax.imshow(images[i], cmap="gray")
        ok = y_true[i] == y_pred[i]
        ax.set_title(f"T: {EMOTIONS[y_true[i]]}\nP: {EMOTIONS[y_pred[i]]}",
                     color="green" if ok else "red", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "sample_predictions.png", dpi=110)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EmotionCNN().to(device)  #يبني الموديل (أوزان عشوائية لسه) وينقله للجهاز.
    model.load_state_dict(torch.load(OUT_DIR / "best_model.pth", map_location=device))

    x_test, y_test = load_split("test")
    probs = predict(model, to_tensor(x_test), device)
    y_pred = probs.argmax(1)  #لكل صورة، بياخد رقم الإحساس صاحب أعلى احتمال

    acc = accuracy_score(y_test, y_pred)   #نسبة الصور اللي الموديل عرفها صح من الكل
    macro_f1 = f1_score(y_test, y_pred, average="macro")  # F1 = 2*P*R / (P+R) لكل إحساس، و macro = متوسط الـ 7 بنفس الوزن
    report = classification_report(y_test, y_pred, target_names=EMOTIONS, digits=3, zero_division=0)  #طلّع تقرير فيه لكل إحساس: precision، recall، f1، وعدد الصور
    cm = confusion_matrix(y_test, y_pred) # جدول 7×7 (حقيقي × متوقع)، وده اللي بيتبعت لـ plot_confusion.

    print(f"\nTest accuracy: {acc:.4f}   Macro F1: {macro_f1:.4f}\n")
    print(report)
    (OUT_DIR / "classification_report.txt").write_text(report)
    (OUT_DIR / "metrics.json").write_text(json.dumps(
        {"test_accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4), "test_images": len(y_test)}, indent=1))

    hist_file = OUT_DIR / "history.json"
    if hist_file.exists():
        plot_curves(json.loads(hist_file.read_text()))
    plot_confusion(cm)
    plot_samples(x_test, y_test, y_pred)
    print("Plots and reports saved to", OUT_DIR.resolve())


if __name__ == "__main__":
    main()
