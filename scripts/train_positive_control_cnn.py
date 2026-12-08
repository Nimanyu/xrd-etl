
import csv
import json
import random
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

DATA_DIR = Path("data/positive_control")
RESULTS_DIR = Path("results/positive_control_cnn")

SEED = 42
BATCH_SIZE = 128
MAX_EPOCHS = 15
PATIENCE = 5
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
CPU_THREADS = 12

HIDDEN_1 = 256
HIDDEN_2 = 256
DROPOUT = 0.15


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(CPU_THREADS)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

with (DATA_DIR / "metadata.json").open() as f:
    metadata = json.load(f)

N_CLASS = metadata["n_class"]
N_FEATURES = metadata["n_features"]

CLASS_TO_SG = {
    int(k): int(v)
    for k, v in metadata["class_to_space_group"].items()
}

print("Device: CPU")
print("CPU threads:", torch.get_num_threads())
print("Classes:", N_CLASS)
print("Features per pattern:", N_FEATURES)


# ============================================================
# LOAD AND NORMALIZE DATA
# ============================================================

def load_split(name):
    X = np.array(
        np.load(DATA_DIR / f"X_{name}.npy", mmap_mode="r"),
        dtype=np.float32,
        copy=True,
    )

    y = np.array(
        np.load(DATA_DIR / f"y_{name}.npy"),
        dtype=np.int64,
        copy=True,
    )

    if X.ndim != 2 or X.shape[1] != N_FEATURES:
        raise ValueError(f"Unexpected feature shape: {X.shape}")

    if len(X) != len(y):
        raise ValueError("Feature/label count mismatch")

    if not np.all(np.isfinite(X)):
        raise ValueError(f"Non-finite features in {name}")

    if np.any(X < 0):
        raise ValueError(f"Negative intensity in {name}")

    if np.any((y < 0) | (y >= N_CLASS)):
        raise ValueError(f"Invalid class index in {name}")

    # Normalize each diffraction pattern by its maximum.
    # This preserves relative peak intensities.
    maxima = X.max(axis=1, keepdims=True)
    X /= np.maximum(maxima, 1e-8)

    return (
        torch.from_numpy(X),
        torch.from_numpy(y),
    )


print("\nLoading training data...", flush=True)
X_train, y_train = load_split("train")

print("Loading validation data...", flush=True)
X_val, y_val = load_split("val")

print("Training:", tuple(X_train.shape))
print("Validation:", tuple(X_val.shape))

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(SEED),
)

val_loader = DataLoader(
    TensorDataset(X_val, y_val),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


# ============================================================
# MODEL
# ============================================================

class XRDNet(nn.Module):

    def __init__(
        self,
        width=32,
        head_width=128,
        dropout=0.15,
        batch_norm=False,
    ):
        super().__init__()

        layers = []
        in_channels = 1

        for out_channels in [
            width,
            width * 2,
            width * 4,
        ]:

            layers.append(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=7,
                    padding=3,
                )
            )

            if batch_norm:
                layers.append(
                    nn.BatchNorm1d(out_channels)
                )

            layers.append(nn.ReLU())
            layers.append(nn.MaxPool1d(2))

            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        n_flat = width * 4 * (N_FEATURES // 8)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_flat, head_width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_width, N_CLASS),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.features(x)
        return self.classifier(x)

model = XRDNet()

n_parameters = sum(
    p.numel() for p in model.parameters()
)

print("Trainable parameters:", f"{n_parameters:,}")

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


# ============================================================
# EVALUATION METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):
    cm = np.zeros(
        (N_CLASS, N_CLASS),
        dtype=np.int64,
    )

    np.add.at(cm, (y_true, y_pred), 1)

    tp = np.diag(cm).astype(np.float64)
    actual = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)

    precision = np.divide(
        tp,
        predicted,
        out=np.zeros_like(tp),
        where=predicted > 0,
    )

    recall = np.divide(
        tp,
        actual,
        out=np.zeros_like(tp),
        where=actual > 0,
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )

    accuracy = float(tp.sum() / cm.sum())

    return {
        "accuracy": accuracy,
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class_f1": f1.tolist(),
        "per_class_recall": recall.tolist(),
        "confusion_matrix": cm.tolist(),
    }


@torch.no_grad()
def evaluate(loader):
    model.eval()

    total_loss = 0.0
    predictions = []
    targets = []

    for X, y in loader:
        logits = model(X)
        loss = criterion(logits, y)

        total_loss += loss.item() * len(y)

        predictions.append(
            logits.argmax(dim=1).cpu().numpy()
        )
        targets.append(y.cpu().numpy())

    y_true = np.concatenate(targets)
    y_pred = np.concatenate(predictions)

    metrics = calculate_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / len(y_true)

    return metrics


# ============================================================
# TRAINING
# ============================================================

history = []

best_val_loss = float("inf")
best_epoch = 0
epochs_without_improvement = 0

model_path = RESULTS_DIR / "best_model.pt"

print("\nStarting training...\n", flush=True)

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()

    total_train_loss = 0.0
    correct = 0
    n_seen = 0

    for X, y in train_loader:
        optimizer.zero_grad(set_to_none=True)

        logits = model(X)
        loss = criterion(logits, y)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n_seen += len(y)

    train_loss = total_train_loss / n_seen
    train_accuracy = correct / n_seen

    val_metrics = evaluate(val_loader)

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_metrics["loss"],
        "val_accuracy": val_metrics["accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
    })

    print(
        f"Epoch {epoch:02d} | "
        f"train loss {train_loss:.4f} | "
        f"train acc {train_accuracy:.3f} | "
        f"val loss {val_metrics['loss']:.4f} | "
        f"val acc {val_metrics['accuracy']:.3f} | "
        f"val F1 {val_metrics['macro_f1']:.3f}",
        flush=True,
    )

    if val_metrics["loss"] < best_val_loss - 1e-4:
        best_val_loss = val_metrics["loss"]
        best_epoch = epoch
        epochs_without_improvement = 0

        torch.save(model.state_dict(), model_path)

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break


# ============================================================
# RESTORE BEST MODEL
# ============================================================

model.load_state_dict(
    torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )
)

print(f"\nBest validation-loss epoch: {best_epoch}")

best_val_metrics = evaluate(val_loader)

# Release training memory before loading test data.
del X_train, X_val, train_loader, val_loader


# ============================================================
# FINAL HELD-OUT TEST
# ============================================================

print("\nEvaluating held-out test set...", flush=True)

X_test, y_test = load_split("test")

test_loader = DataLoader(
    TensorDataset(X_test, y_test),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

test_metrics = evaluate(test_loader)


# ============================================================
# DUMMY BASELINE
# ============================================================

train_counts = np.array([
    metadata["class_counts"][str(CLASS_TO_SG[i])]["train"]
    for i in range(N_CLASS)
])

majority_class = int(np.argmax(train_counts))

y_true = y_test.numpy()

dummy_predictions = np.full(
    len(y_true),
    majority_class,
    dtype=np.int64,
)

dummy_metrics = calculate_metrics(
    y_true,
    dummy_predictions,
)


# ============================================================
# SAVE RESULTS
# ============================================================

results = {
    "experiment": "Synthetic positive control",
    "source": metadata["source"],
    "n_class": N_CLASS,
    "n_features": N_FEATURES,
    "class_to_space_group": CLASS_TO_SG,
    "seed": SEED,
    "best_epoch": best_epoch,
    "model_parameters": n_parameters,
    "hyperparameters": {
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "cnn_width": 32,
        "head_width": 128,
        "dropout": DROPOUT,
        "normalization": "per-pattern maximum",
        "class_weighting": False,
    },
    "validation": best_val_metrics,
    "test": test_metrics,
    "dummy_test": dummy_metrics,
    "dummy_majority_space_group": CLASS_TO_SG[majority_class],
    "history": history,
}

with (RESULTS_DIR / "results.json").open("w") as f:
    json.dump(results, f, indent=2)

# Save training history as CSV.
with (RESULTS_DIR / "history.csv").open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(history[0]),
    )
    writer.writeheader()
    writer.writerows(history)

# Save confusion matrix.
np.savetxt(
    RESULTS_DIR / "confusion_matrix.csv",
    np.asarray(test_metrics["confusion_matrix"]),
    delimiter=",",
    fmt="%d",
)

# Training curves.
epochs = [h["epoch"] for h in history]

plt.figure(figsize=(7, 4))
plt.plot(
    epochs,
    [h["train_loss"] for h in history],
    label="Training",
)
plt.plot(
    epochs,
    [h["val_loss"] for h in history],
    label="Validation",
)

plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.title("Synthetic positive-control CNN training")
plt.legend()
plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "training_curve.png",
    dpi=160,
)
plt.close()

# Confusion matrix figure.
cm = np.asarray(test_metrics["confusion_matrix"])
sg_labels = [str(CLASS_TO_SG[i]) for i in range(N_CLASS)]

fig, ax = plt.subplots(figsize=(6, 5))
image = ax.imshow(cm, cmap="Blues")

ax.set_xticks(range(N_CLASS), sg_labels)
ax.set_yticks(range(N_CLASS), sg_labels)

ax.set_xlabel("Predicted space group")
ax.set_ylabel("True space group")
ax.set_title("Positive-control CNN test confusion matrix")

for i in range(N_CLASS):
    for j in range(N_CLASS):
        ax.text(
            j, i, str(cm[i, j]),
            ha="center", va="center",
            fontsize=9,
            color="white" if cm[i, j] > cm.max() / 2 else "black",
        )

fig.colorbar(image, ax=ax)
fig.tight_layout()
fig.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=160,
)
plt.close(fig)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========================================")
print("FINAL HELD-OUT TEST RESULTS")
print("========================================")

print(
    f"CNN accuracy:          "
    f"{test_metrics['accuracy']:.4f}"
)
print(
    f"CNN balanced accuracy: "
    f"{test_metrics['balanced_accuracy']:.4f}"
)
print(
    f"CNN macro-F1:          "
    f"{test_metrics['macro_f1']:.4f}"
)

print("\nMajority-class dummy baseline:")

print(
    f"Dummy accuracy:        "
    f"{dummy_metrics['accuracy']:.4f}"
)
print(
    f"Dummy balanced acc:    "
    f"{dummy_metrics['balanced_accuracy']:.4f}"
)
print(
    f"Dummy macro-F1:        "
    f"{dummy_metrics['macro_f1']:.4f}"
)

print("\nPer-class test F1:")
for i in range(N_CLASS):
    print(
        f"  SG {CLASS_TO_SG[i]:3d}: "
        f"{test_metrics['per_class_f1'][i]:.4f}"
    )

print(f"\nResults saved to: {RESULTS_DIR.resolve()}")
