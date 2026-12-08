
import csv
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# CONFIGURATION
# ============================================================

WIDTHS = [32]
DEPTHS = [3]

MAX_EPOCHS = 25
PATIENCE = 25
BATCH_SIZE = 128
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.001
DROPOUT = 0.30

CLASS_WEIGHTED = False

SEED = 42
CPU_THREADS = 12

DATA_DIR = Path("data/simpod_grouped_downsample_8")
OUTPUT_DIR = Path("results/grouped_moderate_cnn")


# ============================================================
# INITIALIZATION
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(CPU_THREADS)

with (DATA_DIR / "metadata.json").open() as f:
    metadata = json.load(f)

N_CLASS = metadata["n_class"]
N_FEATURES = metadata["n_features"]


def reset_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


# ============================================================
# LOAD DATA
# ============================================================

def load_split(name):
    X = np.array(
        np.load(
            DATA_DIR / f"X_{name}.npy",
            mmap_mode="r",
        ),
        dtype=np.float32,
        copy=True,
    )

    y = np.load(DATA_DIR / f"y_{name}.npy")

    X /= np.maximum(
        X.max(axis=1, keepdims=True),
        1e-8,
    )

    return (
        torch.from_numpy(X),
        torch.from_numpy(y.astype(np.int64)),
    )


print("Loading data...", flush=True)

X_train, y_train = load_split("train")
X_val, y_val = load_split("val")

train_dataset = TensorDataset(X_train, y_train)

val_loader = DataLoader(
    TensorDataset(X_val, y_val),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

print("Training:", tuple(X_train.shape))
print("Validation:", tuple(X_val.shape))
print("Classes:", N_CLASS)
print("Architectures:", len(WIDTHS) * len(DEPTHS))


# ============================================================
# CLASS WEIGHTS
# ============================================================

counts = torch.bincount(
    y_train,
    minlength=N_CLASS,
).float()

class_weights = len(y_train) / (N_CLASS * counts)

if CLASS_WEIGHTED:
    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )
else:
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

# Always use unweighted cross-entropy for validation.
validation_criterion = nn.CrossEntropyLoss()


# ============================================================
# CONFIGURABLE MLP
# ============================================================



class XRDMLP(nn.Module):

    def __init__(self, width, depth):
        super().__init__()

        self.features = nn.Sequential(

            # Convolutional block 1
            nn.Conv1d(
                1, width,
                kernel_size=7,
                padding=3,
            ),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Convolutional block 2
            nn.Conv1d(
                width, width * 2,
                kernel_size=7,
                padding=3,
            ),
            nn.BatchNorm1d(width * 2),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Convolutional block 3
            nn.Conv1d(
                width * 2, width * 4,
                kernel_size=7,
                padding=3,
            ),
            nn.BatchNorm1d(width * 4),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

        # Determine flattened size without modifying
        # batch normalization running statistics.
        self.features.eval()

        with torch.no_grad():
            dummy = torch.zeros(1, 1, N_FEATURES)
            n_flat = self.features(dummy).numel()

        self.features.train()

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_flat, 64),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(64, N_CLASS),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.features(x)
        return self.classifier(x)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(cm):
    tp = np.diag(cm).astype(float)

    actual = cm.sum(axis=1)
    predicted = cm.sum(axis=0)

    recall = np.divide(
        tp,
        actual,
        out=np.zeros(N_CLASS),
        where=actual > 0,
    )

    f1 = np.divide(
        2 * tp,
        actual + predicted,
        out=np.zeros(N_CLASS),
        where=(actual + predicted) > 0,
    )

    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
    }


@torch.no_grad()
def evaluate(model):
    model.eval()

    loss_sum = 0.0
    n_samples = 0

    cm = np.zeros(
        (N_CLASS, N_CLASS),
        dtype=np.int64,
    )

    for X, y in val_loader:
        logits = model(X)

        loss = validation_criterion(logits, y)

        pred = logits.argmax(dim=1)

        loss_sum += loss.item() * len(y)
        n_samples += len(y)

        np.add.at(
            cm,
            (y.numpy(), pred.numpy()),
            1,
        )

    metrics = calculate_metrics(cm)
    metrics["loss"] = loss_sum / n_samples

    return metrics


# ============================================================
# TRAIN ONE ARCHITECTURE
# ============================================================

def train_model(width, depth):

    reset_seed()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
    )

    model = XRDMLP(width, depth)

    n_parameters = sum(
        p.numel() for p in model.parameters()
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    name = f"depth_{depth}_width_{width}"

    history = []

    best_f1 = -1.0
    best_epoch = 0
    best_metrics = None
    best_state = None
    stale_epochs = 0

    start_time = time.perf_counter()

    print("\n" + "=" * 60)
    print(
        f"Depth: {depth} | Width: {width} | "
        f"Parameters: {n_parameters:,}"
    )
    print("=" * 60, flush=True)

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        train_loss_sum = 0.0
        loss_denominator = 0.0
        correct = 0
        n_seen = 0

        for X, y in train_loader:

            optimizer.zero_grad(set_to_none=True)

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            if CLASS_WEIGHTED:
                denominator = class_weights[y].sum().item()
            else:
                denominator = len(y)

            train_loss_sum += loss.item() * denominator
            loss_denominator += denominator

            correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

            n_seen += len(y)

        train_loss = train_loss_sum / loss_denominator
        train_accuracy = correct / n_seen

        val = evaluate(model)

        torch.save(
            model.state_dict(),
            OUTPUT_DIR / f"epoch_{epoch:02d}.pt",
        )


        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
            "val_balanced_accuracy": val["balanced_accuracy"],
        })

        print(
            f"Epoch {epoch:02d} | "
            f"Train acc {train_accuracy:.3f} | "
            f"Val acc {val['accuracy']:.3f} | "
            f"Val F1 {val['macro_f1']:.3f} | "
            f"Val loss {val['loss']:.4f}",
            flush=True,
        )

        if val["macro_f1"] > best_f1 + 1e-5:

            best_f1 = val["macro_f1"]
            best_epoch = epoch
            best_metrics = val.copy()

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

            stale_epochs = 0

        else:
            stale_epochs += 1

        if stale_epochs >= PATIENCE:
            print("Early stopping.")
            break

    duration = time.perf_counter() - start_time

    model.load_state_dict(best_state)

    torch.save(
        best_state,
        OUTPUT_DIR / f"{name}.pt",
    )

    with (
        OUTPUT_DIR / f"{name}_history.json"
    ).open("w") as f:
        json.dump(history, f, indent=2)

    result = {
        "depth": depth,
        "width": width,
        "parameters": n_parameters,
        "best_epoch": best_epoch,
        "epochs_trained": len(history),
        "val_accuracy": best_metrics["accuracy"],
        "val_balanced_accuracy": best_metrics["balanced_accuracy"],
        "val_macro_f1": best_metrics["macro_f1"],
        "val_loss": best_metrics["loss"],
        "duration_seconds": duration,
        "checkpoint": f"{name}.pt",
    }

    print(
        f"\nBest epoch: {best_epoch} | "
        f"F1: {best_f1:.4f} | "
        f"Duration: {duration:.1f} s",
        flush=True,
    )

    return result


# ============================================================
# SAVE GRID RESULTS
# ============================================================

def save_results(results):

    ranked = sorted(
        results,
        key=lambda r: (
            -r["val_macro_f1"],
            r["val_loss"],
            r["parameters"],
        ),
    )

    with (OUTPUT_DIR / "grid_results.csv").open(
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(ranked[0]),
        )

        writer.writeheader()
        writer.writerows(ranked)

    summary = {
        "widths": WIDTHS,
        "depths": DEPTHS,
        "n_class": N_CLASS,
        "n_features": N_FEATURES,
        "seed": SEED,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "dropout": DROPOUT,
        "class_weighted": CLASS_WEIGHTED,
        "selection_metric": "validation_macro_f1",
        "best_model": ranked[0],
        "results": ranked,
    }

    with (OUTPUT_DIR / "grid_results.json").open("w") as f:
        json.dump(summary, f, indent=2)


# ============================================================
# HEATMAPS
# ============================================================

def plot_heatmap(results, metric, title, filename,
                 lower_is_better=False):

    matrix = np.full(
        (len(DEPTHS), len(WIDTHS)),
        np.nan,
    )

    for result in results:

        i = DEPTHS.index(result["depth"])
        j = WIDTHS.index(result["width"])

        matrix[i, j] = result[metric]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    cmap = "viridis_r" if lower_is_better else "viridis"

    image = ax.imshow(
        matrix,
        cmap=cmap,
        aspect="auto",
    )

    ax.set_xticks(
        range(len(WIDTHS)),
        WIDTHS,
    )

    ax.set_yticks(
        range(len(DEPTHS)),
        DEPTHS,
    )

    ax.set_xlabel("Hidden layer width")
    ax.set_ylabel("Number of hidden layers")
    ax.set_title(title)

    for i in range(len(DEPTHS)):
        for j in range(len(WIDTHS)):

            value = matrix[i, j]

            if np.isfinite(value):

                normalized = image.norm(value)

                color = (
                    "black" if normalized > 0.6
                    else "white"
                )

                ax.text(
                    j, i,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=12,
                )

    fig.colorbar(image, ax=ax)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=180,
    )

    plt.close(fig)


# ============================================================
# RUN GRID SEARCH
# ============================================================

results = []

total_models = len(DEPTHS) * len(WIDTHS)
grid_start = time.perf_counter()

for depth in DEPTHS:
    for width in WIDTHS:

        print(
            f"\nModel {len(results) + 1}/{total_models}",
            flush=True,
        )

        result = train_model(width, depth)
        results.append(result)

        # Save after every completed architecture.
        save_results(results)

        plot_heatmap(
            results,
            "val_macro_f1",
            "Validation macro-F1",
            "heatmap_f1.png",
        )

        plot_heatmap(
            results,
            "val_accuracy",
            "Validation accuracy",
            "heatmap_accuracy.png",
        )

        plot_heatmap(
            results,
            "val_loss",
            "Validation cross-entropy loss",
            "heatmap_loss.png",
            lower_is_better=True,
        )


# ============================================================
# LEARNING CURVES
# ============================================================

fig, axes = plt.subplots(
    len(DEPTHS),
    len(WIDTHS),
    figsize=(15, 10),
    squeeze=False,
)

for i, depth in enumerate(DEPTHS):
    for j, width in enumerate(WIDTHS):

        name = f"depth_{depth}_width_{width}"

        with (
            OUTPUT_DIR / f"{name}_history.json"
        ).open() as f:
            history = json.load(f)

        ax = axes[i, j]

        epochs = [h["epoch"] for h in history]

        ax.plot(
            epochs,
            [h["train_loss"] for h in history],
            label="Train loss",
        )

        ax.plot(
            epochs,
            [h["val_loss"] for h in history],
            label="Val loss",
        )

        ax.set_title(f"Depth {depth}, Width {width}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")

        if i == 0 and j == 0:
            ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "all_learning_curves.png",
    dpi=180,
)

plt.close(fig)


# ============================================================
# FINAL RANKING
# ============================================================

results.sort(
    key=lambda r: (
        -r["val_macro_f1"],
        r["val_loss"],
        r["parameters"],
    ),
)

best = results[0]

print("\n" + "=" * 76)
print("FINAL GRID SEARCH RANKING")
print("=" * 76)

print(
    f"{'Depth':>5} "
    f"{'Width':>5} "
    f"{'Params':>10} "
    f"{'Accuracy':>9} "
    f"{'Macro-F1':>9} "
    f"{'Loss':>8} "
    f"{'Epoch':>6}"
)

for r in results:

    print(
        f"{r['depth']:5d} "
        f"{r['width']:5d} "
        f"{r['parameters']:10,d} "
        f"{r['val_accuracy']:9.4f} "
        f"{r['val_macro_f1']:9.4f} "
        f"{r['val_loss']:8.4f} "
        f"{r['best_epoch']:6d}"
    )

print("\nBEST ARCHITECTURE")
print("Depth:", best["depth"])
print("Width:", best["width"])
print("Validation macro-F1:", best["val_macro_f1"])
print("Validation accuracy:", best["val_accuracy"])

print(
    "\nTotal grid duration:",
    f"{(time.perf_counter() - grid_start) / 60:.2f} minutes",
)

print("Results:", OUTPUT_DIR.resolve())
