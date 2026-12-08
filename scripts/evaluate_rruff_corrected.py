
import json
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

DATA_DIR = Path("data/rruff_corrected")
OUTPUT_DIR = Path("results/corrected_rruff_test")

DOWNSAMPLE_FACTOR = 1
BATCH_SIZE = 128
CPU_THREADS = 6

torch.set_num_threads(CPU_THREADS)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD METADATA AND HELD-OUT TEST DATA
# ============================================================

with (DATA_DIR / "metadata.json").open() as f:
    metadata = json.load(f)

N_CLASS = metadata["n_class"]

CLASS_TO_SG = {
    int(k): int(v)
    for k, v in metadata["class_to_space_group"].items()
}

SG_LABELS = [
    str(CLASS_TO_SG[i])
    for i in range(N_CLASS)
]

X = np.load(
    DATA_DIR / "X_test.npy",
    mmap_mode="r",
)

y = np.load(DATA_DIR / "y_test.npy")

N_FEATURES = X.shape[1] // DOWNSAMPLE_FACTOR

assert X.shape[1] % DOWNSAMPLE_FACTOR == 0
assert len(X) == len(y)

# Identical preprocessing to the training datasets.
X_test = X.reshape(
    len(X),
    N_FEATURES,
    DOWNSAMPLE_FACTOR,
).mean(axis=2)

X_test = X_test.astype(np.float32)

X_test /= np.maximum(
    X_test.max(axis=1, keepdims=True),
    1e-8,
)

y_test = y.astype(np.int64)

test_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(X_test),
        torch.from_numpy(y_test),
    ),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

print("Test dataset:", X_test.shape)
print("Space groups:", SG_LABELS)


# ============================================================
# CNN ARCHITECTURE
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


# ============================================================
# EVALUATION METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    cm = np.zeros(
        (N_CLASS, N_CLASS),
        dtype=np.int64,
    )

    np.add.at(cm, (y_true, y_pred), 1)

    tp = np.diag(cm).astype(float)
    actual = cm.sum(axis=1)
    predicted = cm.sum(axis=0)

    recall = np.divide(
        tp,
        actual,
        out=np.zeros(N_CLASS),
        where=actual > 0,
    )

    precision = np.divide(
        tp,
        predicted,
        out=np.zeros(N_CLASS),
        where=predicted > 0,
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
        "per_class": {
            SG_LABELS[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(actual[i]),
                "predicted_count": int(predicted[i]),
            }
            for i in range(N_CLASS)
        },
        "confusion_matrix": cm.tolist(),
    }


@torch.no_grad()
def evaluate(model):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    loss_sum = 0.0
    predictions = []
    probabilities = []
    targets = []

    for X_batch, y_batch in test_loader:

        logits = model(X_batch)

        loss_sum += (
            criterion(logits, y_batch).item()
            * len(y_batch)
        )

        predictions.append(
            logits.argmax(dim=1).numpy()
        )

        probabilities.append(
            logits.softmax(dim=1).numpy()
        )

        targets.append(y_batch.numpy())

    y_true = np.concatenate(targets)
    y_pred = np.concatenate(predictions)
    probs = np.concatenate(probabilities)

    metrics = calculate_metrics(y_true, y_pred)

    metrics["loss"] = loss_sum / len(y_true)

    metrics["mean_confidence"] = float(
        probs.max(axis=1).mean()
    )

    incorrect = y_true != y_pred

    if incorrect.any():
        metrics["mean_incorrect_confidence"] = float(
            probs.max(axis=1)[incorrect].mean()
        )

    return metrics, y_pred, probs


# ============================================================
# FROZEN MODELS
# ============================================================

MODELS = {
    "original_cnn": {
        "checkpoint": Path(
            "results/cnn_search/depth_3_width_32.pt"
        ),
        "epoch": max(
            json.loads(Path(
                "results/cnn_search/depth_3_width_32_history.json"
            ).read_text()),
            key=lambda h: h["val_macro_f1"],
        )["epoch"],
        "width": 32,
        "head_width": 128,
        "dropout": 0.15,
        "batch_norm": False,
    },

    "moderate_cnn": {
        "checkpoint": Path(
            "results/moderate_cnn/epoch_25.pt"
        ),
        "epoch": 25,
        "width": 32,
        "head_width": 64,
        "dropout": 0.30,
        "batch_norm": True,
    },
}

results = {}


# ============================================================
# EVALUATE BOTH MODELS WITHOUT TRAINING
# ============================================================

for name, config in MODELS.items():

    print("\n" + "=" * 60)
    print("Evaluating:", name)
    print("=" * 60)

    model = XRDNet(
        width=config["width"],
        head_width=config["head_width"],
        dropout=config["dropout"],
        batch_norm=config["batch_norm"],
    )

    state = torch.load(
        config["checkpoint"],
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state, strict=True)

    metrics, predictions, probabilities = evaluate(model)

    metrics["epoch"] = config["epoch"]

    metrics["parameters"] = sum(
        p.numel() for p in model.parameters()
    )

    metrics["checkpoint"] = str(config["checkpoint"])

    results[name] = metrics

    np.save(
        OUTPUT_DIR / f"{name}_predictions.npy",
        predictions,
    )

    np.save(
        OUTPUT_DIR / f"{name}_probabilities.npy",
        probabilities,
    )

    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"Macro-F1:          {metrics['macro_f1']:.4f}")
    print(f"Cross entropy:     {metrics['loss']:.4f}")

    print(
        "Mean confidence:",
        f"{metrics['mean_confidence']:.4f}",
    )

    print(
        "Confidence on wrong predictions:",
        f"{metrics['mean_incorrect_confidence']:.4f}",
    )

    print("\nPer-class metrics:")

    for sg, m in metrics["per_class"].items():

        print(
            f"SG {sg:>3s} | "
            f"Precision {m['precision']:.3f} | "
            f"Recall {m['recall']:.3f} | "
            f"F1 {m['f1']:.3f} | "
            f"N={m['support']}"
        )


# ============================================================
# MAJORITY-CLASS DUMMY
# ============================================================

train_labels = np.load("data/simpod/y_train.npy")

train_counts = np.bincount(
    train_labels,
    minlength=N_CLASS,
)

majority_class = int(train_counts.argmax())

dummy_predictions = np.full(
    len(y_test),
    majority_class,
    dtype=np.int64,
)

results["dummy"] = calculate_metrics(
    y_test,
    dummy_predictions,
)

# Probabilistic baseline using training class frequencies.
# Hard predictions are still the majority class.
class_priors = train_counts / train_counts.sum()

results["dummy"]["loss"] = float(
    -np.log(class_priors[y_test]).mean()
)

results["dummy"]["majority_space_group"] = (
    CLASS_TO_SG[majority_class]
)


# ============================================================
# SAVE RESULTS
# ============================================================

summary = {
    "dataset": metadata["source"],
    "test_samples": len(y_test),
    "n_class": N_CLASS,
    "n_features": N_FEATURES,
    "space_groups": SG_LABELS,
    "downsampling_factor": metadata["downsampling_factor"],
    "downsampling_method": "average pooling",
    "normalization": "per-pattern maximum",
    "results": results,
}

with (OUTPUT_DIR / "results.json").open("w") as f:
    json.dump(summary, f, indent=2)


# ============================================================
# PLOT NORMALIZED CONFUSION MATRICES
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 4.5),
)

titles = {
    "original_cnn": "Original CNN",
    "moderate_cnn": "Moderate CNN",
    "dummy": "Dummy baseline",
}

for ax, (name, metrics) in zip(axes, results.items()):

    cm = np.asarray(
        metrics["confusion_matrix"],
        dtype=float,
    )

    cm_normalized = cm / np.maximum(
        cm.sum(axis=1, keepdims=True),
        1,
    )

    image = ax.imshow(
        cm_normalized,
        cmap="Blues",
        vmin=0,
        vmax=1,
    )

    ax.set_xticks(range(N_CLASS), SG_LABELS)
    ax.set_yticks(range(N_CLASS), SG_LABELS)

    ax.set_xlabel("Predicted space group")
    ax.set_ylabel("True space group")

    ax.set_title(
        titles[name]
        + f"\nMacro-F1 = {metrics['macro_f1']:.3f}"
    )

    for i in range(N_CLASS):
        for j in range(N_CLASS):

            value = cm_normalized[i, j]

            ax.text(
                j, i,
                f"{value:.0%}",
                ha="center",
                va="center",
                color="white" if value > 0.5 else "black",
            )

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "confusion_matrices.png",
    dpi=180,
)

plt.close(fig)


# ============================================================
# PERFORMANCE COMPARISON
# ============================================================

names = list(results)
positions = np.arange(len(names))

fig, ax = plt.subplots(figsize=(8, 5))

for i, (metric, label) in enumerate([
    ("accuracy", "Accuracy"),
    ("balanced_accuracy", "Balanced accuracy"),
    ("macro_f1", "Macro-F1"),
]):

    ax.bar(
        positions + (i - 1) * 0.24,
        [results[n][metric] for n in names],
        width=0.24,
        label=label,
    )

ax.set_xticks(
    positions,
    [titles[n] for n in names],
)

ax.set_ylim(0, 1)
ax.set_ylabel("Score")
ax.set_title("Experimental RRUFF test performance")
ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "model_comparison.png",
    dpi=180,
)

plt.close(fig)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 76)
print("FINAL EXPERIMENTAL RRUFF TEST RESULTS")
print("=" * 76)

print(
    f"{'Model':<20}"
    f"{'Accuracy':>12}"
    f"{'Balanced':>12}"
    f"{'Macro-F1':>12}"
    f"{'Loss':>12}"
)

for name, m in results.items():

    print(
        f"{name:<20}"
        f"{m['accuracy']:12.4f}"
        f"{m['balanced_accuracy']:12.4f}"
        f"{m['macro_f1']:12.4f}"
        f"{m['loss']:12.4f}"
    )

print("\nResults saved to:", OUTPUT_DIR.resolve())
