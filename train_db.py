"""
Training Pipeline — Raw dB TinyML Bird Sound Classifier
---------------------------------------------------------
Split  : 1200 train + 300 test per species (real chunks only for test)
Model  : BirdTinyML  (model_db.py)
Config : AdamW | LR=0.001 | WD=1e-4 | ReduceLROnPlateau
         CrossEntropyLoss (label_smoothing=0.1) | Batch=16 | Epochs=25
         Dropout(0.5) | BatchNorm | GradientClip(max_norm=1.0)
         SpecAugment (time + frequency masking) during training
"""

import os
import random
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, roc_curve, auc)
from sklearn.preprocessing import label_binarize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm

from model_db import BirdTinyML

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
CSV_PATH    = os.path.join(BASE_DIR, "mel_spectrograms_db_clean.csv")
CKPT_DIR    = os.path.join(BASE_DIR, "checkpoints_db")
IMG_DIR     = os.path.join(BASE_DIR, "images")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(IMG_DIR,  exist_ok=True)

TRAIN_PER_SPECIES = 1200
TEST_PER_SPECIES  = 300
VAL_SPLIT         = 0.2       # 20% of train as validation
NUM_CLASSES       = 10
BATCH_SIZE        = 16
EPOCHS            = 25
LR                = 1e-3
WEIGHT_DECAY      = 1e-4
GRAD_CLIP         = 1.0
LABEL_SMOOTHING   = 0.1

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {DEVICE}")

SPECIES_NAMES = {
    0: "American Robin",       1: "Carolina Wren",
    2: "Northern Raven",       3: "Eurasian Collared Dove",
    4: "Common Starling",      5: "Great Horned Owl",
    6: "Grey Catbird",         7: "House Sparrow",
    8: "House Wren",           9: "Marsh Wren",
}


# ── SpecAugment transform ─────────────────────────────────────────────────────

class SpecAugment:
    """Time and frequency masking (applied on-the-fly during training)."""

    def __init__(self, time_mask=30, freq_mask=15, num_masks=2):
        self.time_mask = time_mask
        self.freq_mask = freq_mask
        self.num_masks = num_masks

    def __call__(self, spec: torch.Tensor) -> torch.Tensor:
        spec = spec.clone()
        _, n_mels, n_frames = spec.shape

        for _ in range(self.num_masks):
            # Frequency masking
            f  = random.randint(1, self.freq_mask)
            f0 = random.randint(0, n_mels - f)
            spec[:, f0:f0 + f, :] = 0.0

            # Time masking
            t  = random.randint(1, self.time_mask)
            t0 = random.randint(0, n_frames - t)
            spec[:, :, t0:t0 + t] = 0.0

        return spec


# ── Dataset ───────────────────────────────────────────────────────────────────

class BirdSpecDataset(Dataset):
    """Pre-loads all .npy chunks into RAM once — eliminates per-batch disk I/O."""

    def __init__(self, records: list, transform=None):
        self.transform = transform
        self.labels    = []
        self.specs     = []

        print(f"  Pre-loading {len(records)} chunks into RAM...", flush=True)
        for path, label in tqdm(records, unit="file", leave=False):
            self.specs.append(torch.from_numpy(
                np.load(path).astype(np.float32)))
            self.labels.append(label)
        print(f"  Done. RAM usage: ~{sum(s.nbytes for s in self.specs)/1e6:.0f} MB", flush=True)

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, idx):
        spec  = self.specs[idx].clone()
        label = self.labels[idx]
        if self.transform:
            spec = self.transform(spec)
        return spec, label


# ── Data split ────────────────────────────────────────────────────────────────

def build_splits(csv_path: str):
    """
    Returns train_records, val_records, test_records
    - Test : TEST_PER_SPECIES real (non-augmented) chunks per species
    - Train: TRAIN_PER_SPECIES chunks per species (real first, then augmented)
    - Val  : VAL_SPLIT fraction of train, stratified
    """
    df = pd.read_csv(csv_path)
    df["is_aug"] = df["augmented"].notna() & (df["augmented"] == True)

    train_recs, val_recs, test_recs = [], [], []

    for label in sorted(df["label"].unique()):
        grp     = df[df["label"] == label]
        real    = grp[~grp["is_aug"]].sample(frac=1, random_state=SEED)
        aug     = grp[grp["is_aug"]].sample(frac=1, random_state=SEED)

        # Test: first TEST_PER_SPECIES real chunks
        test_df = real.iloc[:TEST_PER_SPECIES]
        remaining_real = real.iloc[TEST_PER_SPECIES:]

        # Train pool: remaining real + augmented, take TRAIN_PER_SPECIES
        pool = pd.concat([remaining_real, aug], ignore_index=True)
        pool = pool.sample(frac=1, random_state=SEED)
        train_pool = pool.iloc[:TRAIN_PER_SPECIES]

        # Val split from train pool
        n_val   = int(len(train_pool) * VAL_SPLIT)
        val_df  = train_pool.iloc[:n_val]
        tr_df   = train_pool.iloc[n_val:]

        for row in test_df.itertuples():
            test_recs.append((os.path.join(BASE_DIR, row.filepath.replace("/", os.sep)),
                              int(row.label)))
        for row in val_df.itertuples():
            val_recs.append((os.path.join(BASE_DIR, row.filepath.replace("/", os.sep)),
                             int(row.label)))
        for row in tr_df.itertuples():
            train_recs.append((os.path.join(BASE_DIR, row.filepath.replace("/", os.sep)),
                               int(row.label)))

    print(f"Split  ->  Train: {len(train_recs)}  |  Val: {len(val_recs)}  |  Test: {len(test_recs)}")
    return train_recs, val_recs, test_recs


# ── Plotting ─────────────────────────────────────────────────────────────────

# Short names for confusion matrix axes (prevent label overlap)
SHORT_NAMES = ["Am. Robin","Car. Wren","N. Raven","EC. Dove",
               "Com. Starling","GH. Owl","G. Catbird","H. Sparrow",
               "H. Wren","Marsh Wren"]

DPI = 100   # reduced from 150 — cuts file size ~44%

def plot_results(history, all_labels, all_preds, all_probs, save_dir=None):
    species    = [SPECIES_NAMES[i] for i in range(NUM_CLASSES)]
    epochs     = list(range(1, len(history["train_loss"]) + 1))
    best_epoch = int(np.argmin(history["val_loss"])) + 1

    # ── 1. Training & Validation Loss / Accuracy ──────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle("Training History — Raw dB TinyML Model",
                 fontsize=13, fontweight="bold", y=1.01)

    # Loss
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], "o-", color="#2196F3", ms=3,
            lw=1.8, label="Train Loss")
    ax.plot(epochs, history["val_loss"],   "s-", color="#FF5722", ms=3,
            lw=1.8, label="Val Loss")
    ax.axvline(best_epoch, color="gray", linestyle=":", lw=1,
               label=f"Best epoch ({best_epoch})")
    ax.set_title("Cross-Entropy Loss", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("Loss", fontsize=10)
    ax.set_xlim(1, len(epochs))
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.tick_params(labelsize=9)

    # Accuracy
    ax = axes[1]
    tr_acc = [a * 100 for a in history["train_acc"]]
    va_acc = [a * 100 for a in history["val_acc"]]
    ax.plot(epochs, tr_acc, "o-", color="#2196F3", ms=3, lw=1.8, label="Train Acc")
    ax.plot(epochs, va_acc, "s-", color="#FF5722", ms=3, lw=1.8, label="Val Acc")
    ax.axvline(best_epoch, color="gray", linestyle=":", lw=1)
    ax.annotate(f"Best val: {max(va_acc):.1f}%",
                xy=(best_epoch, max(va_acc)),
                xytext=(best_epoch + 1, max(va_acc) - 5),
                fontsize=8, color="#FF5722",
                arrowprops=dict(arrowstyle="->", color="#FF5722", lw=0.8))
    ax.set_title("Classification Accuracy", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("Accuracy (%)", fontsize=10)
    ax.set_xlim(1, len(epochs))
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.tick_params(labelsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "training_curves_db.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("Saved: training_curves_db.png")

    # ── 2. Confusion Matrix ───────────────────────────────────────────────────
    cm   = confusion_matrix(all_labels, all_preds)
    norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    fig.suptitle("Confusion Matrix — Raw dB TinyML Model",
                 fontsize=13, fontweight="bold")

    for ax, data, title, fmt, cmap in zip(
        axes,
        [cm, norm],
        ["Prediction Counts", "Normalised (Row %)"],
        ["d", ".2f"],
        ["Blues", "YlOrRd"]
    ):
        im = ax.imshow(data, cmap=cmap, aspect="auto")
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=8)
        cb.set_label("Count" if fmt == "d" else "Proportion", fontsize=9)

        ax.set_xticks(range(NUM_CLASSES))
        ax.set_xticklabels(SHORT_NAMES, rotation=40, ha="right", fontsize=9)
        ax.set_yticks(range(NUM_CLASSES))
        ax.set_yticklabels(SHORT_NAMES, fontsize=9)
        ax.set_xlabel("Predicted Label", fontsize=10, labelpad=8)
        ax.set_ylabel("True Label",      fontsize=10, labelpad=8)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)

        thresh = data.max() / 2
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                val = data[i, j]
                ax.text(j, i, format(val, fmt),
                        ha="center", va="center", fontsize=8,
                        color="white" if val > thresh else "black",
                        fontweight="bold" if i == j else "normal")

    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "confusion_matrix_db.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("Saved: confusion_matrix_db.png")

    # ── 3. Per-class F1 Score ─────────────────────────────────────────────────
    f1s     = f1_score(all_labels, all_preds, average=None)
    colors  = plt.cm.RdYlGn(f1s)
    fig, ax = plt.subplots(figsize=(11, 4.5))

    bars = ax.bar(SHORT_NAMES, f1s, color=colors, edgecolor="white", linewidth=0.8,
                  width=0.6, zorder=3)
    ax.axhline(f1s.mean(), color="#E53935", linestyle="--", lw=1.5, zorder=4,
               label=f"Macro Avg F1 = {f1s.mean():.3f}")
    ax.set_ylim(0, 1.12)
    ax.set_title("Per-class F1 Score — Raw dB TinyML Model",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Bird Species", fontsize=10)
    ax.set_ylabel("F1 Score", fontsize=10)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.tick_params(axis="x", labelsize=9)
    ax.tick_params(axis="y", labelsize=9)
    plt.xticks(rotation=30, ha="right")
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "f1_scores_db.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("Saved: f1_scores_db.png")

    # ── 4. ROC Curves (One-vs-Rest) ───────────────────────────────────────────
    labels_bin = label_binarize(all_labels, classes=list(range(NUM_CLASSES)))
    fig, ax    = plt.subplots(figsize=(9, 7))
    tab_colors = plt.cm.tab10(np.linspace(0, 1, NUM_CLASSES))

    for i, (name, color) in enumerate(zip(SHORT_NAMES, tab_colors)):
        fpr, tpr, _ = roc_curve(labels_bin[:, i], all_probs[:, i])
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{name:<14s}  AUC = {roc_auc:.3f}")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=10)
    ax.set_title("ROC Curves — One-vs-Rest\nRaw dB TinyML Model",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5,
              framealpha=0.9, ncol=1)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.tick_params(labelsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "roc_curves_db.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("Saved: roc_curves_db.png")

    # ── 5. Precision / Recall / AUC per class ─────────────────────────────────
    report     = classification_report(all_labels, all_preds, output_dict=True,
                                       target_names=species)
    labels_bin = label_binarize(all_labels, classes=list(range(NUM_CLASSES)))

    precisions, recalls, aucs = [], [], []
    for i in range(NUM_CLASSES):
        precisions.append(report[species[i]]["precision"])
        recalls.append(report[species[i]]["recall"])
        fpr, tpr, _ = roc_curve(labels_bin[:, i], all_probs[:, i])
        aucs.append(auc(fpr, tpr))

    # Horizontal grouped bar chart — easier to read with long names
    fig, ax = plt.subplots(figsize=(10, 6))
    y       = np.arange(NUM_CLASSES)
    h       = 0.26

    bars_p = ax.barh(y + h, precisions, h, label=f"Precision  (avg={np.mean(precisions):.3f})",
                     color="#1976D2", edgecolor="white", linewidth=0.5)
    bars_r = ax.barh(y,     recalls,    h, label=f"Recall     (avg={np.mean(recalls):.3f})",
                     color="#388E3C", edgecolor="white", linewidth=0.5)
    bars_a = ax.barh(y - h, aucs,       h, label=f"AUC-ROC   (avg={np.mean(aucs):.3f})",
                     color="#E64A19", edgecolor="white", linewidth=0.5)

    ax.set_yticks(y)
    ax.set_yticklabels(SHORT_NAMES, fontsize=10)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Score", fontsize=10)
    ax.set_title("Per-class Precision, Recall & AUC-ROC\nRaw dB TinyML Model",
                 fontsize=12, fontweight="bold")
    ax.axvline(1.0, color="gray", linestyle=":", lw=1, alpha=0.6)
    ax.legend(fontsize=9, loc="lower right", framealpha=0.9)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.tick_params(labelsize=9)

    for bars, vals in [(bars_p, precisions), (bars_r, recalls), (bars_a, aucs)]:
        for bar, val in zip(bars, vals):
            ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f}", va="center", fontsize=7.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, "precision_recall_auc_db.png"),
                dpi=DPI, bbox_inches="tight")
    plt.close()
    print("Saved: precision_recall_auc_db.png")


# ── Training helpers ──────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, train: bool):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for specs, labels in loader:
            specs  = specs.to(DEVICE)
            labels = labels.to(DEVICE)

            if train:
                optimizer.zero_grad()

            logits = model(specs)
            loss   = criterion(logits, labels)

            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()

            total_loss += loss.item() * len(labels)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += len(labels)

    return total_loss / total, correct / total


# ── Main training loop ────────────────────────────────────────────────────────

def train():
    # Data
    train_recs, val_recs, test_recs = build_splits(CSV_PATH)

    spec_aug     = SpecAugment(time_mask=30, freq_mask=15, num_masks=2)
    train_set    = BirdSpecDataset(train_recs, transform=spec_aug)
    val_set      = BirdSpecDataset(val_recs)
    test_set     = BirdSpecDataset(test_recs)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0, pin_memory=True)

    # Model
    model     = BirdTinyML(num_classes=NUM_CLASSES).to(DEVICE)
    print(f"Params : {model.count_parameters():,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                  patience=3, verbose=True)

    best_val_loss = float("inf")
    history       = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}

    print(f"\n{'Epoch':>6} {'Tr Loss':>9} {'Tr Acc':>8} {'Va Loss':>9} {'Va Acc':>8} {'LR':>10}")
    print("-" * 60)

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, train=True)
        va_loss, va_acc = run_epoch(model, val_loader,   criterion, optimizer, train=False)
        scheduler.step(va_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["lr"].append(current_lr)

        print(f"{epoch:>6} {tr_loss:>9.4f} {tr_acc:>7.2%} {va_loss:>9.4f} {va_acc:>7.2%} {current_lr:>10.2e}", flush=True)

        # Save best model
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(model.state_dict(),
                       os.path.join(CKPT_DIR, "best_model_db.pth"))

    # Save final model
    torch.save(model.state_dict(), os.path.join(CKPT_DIR, "final_model_db.pth"))

    # Save history
    with open(os.path.join(CKPT_DIR, "history_db.json"), "w") as f:
        json.dump(history, f, indent=2)

    # ── Test evaluation ───────────────────────────────────────────────────────
    print("\n--- Test Evaluation (best model) ---")
    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "best_model_db.pth"),
                                     map_location=DEVICE))
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for specs, labels in test_loader:
            specs   = specs.to(DEVICE)
            logits  = model(specs)
            probs   = torch.softmax(logits, dim=1).cpu().numpy()
            preds   = logits.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs)

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)
    test_acc   = (all_preds == all_labels).mean()

    print(f"Test Accuracy : {test_acc:.4f}  ({test_acc*100:.2f}%)\n")
    print(classification_report(
        all_labels, all_preds,
        target_names=[SPECIES_NAMES[i] for i in range(NUM_CLASSES)]
    ))

    # Save test results
    results = {
        "test_accuracy": float(test_acc),
        "per_class": classification_report(
            all_labels, all_preds,
            target_names=[SPECIES_NAMES[i] for i in range(NUM_CLASSES)],
            output_dict=True
        ),
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist(),
    }
    with open(os.path.join(CKPT_DIR, "test_results_db.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ── Generate all graphs ───────────────────────────────────────────────────
    print("\n--- Generating graphs ---")
    plot_results(history, all_labels, all_preds, all_probs)

    print(f"\nAll outputs saved to: {CKPT_DIR}")
    return history, results


if __name__ == "__main__":
    train()
