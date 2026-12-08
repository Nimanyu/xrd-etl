import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

OUT = Path("results/presentation")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 15,
    "legend.fontsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

MODELS = [
    "original_cnn",
    "moderate_cnn",
    "weighted_cnn",
    "dummy",
]

NAMES = [
    "Original CNN",
    "Moderate CNN",
    "Weighted CNN",
    "Dummy",
]

COLORS = [
    "#3566A5",
    "#E18B32",
    "#32936F",
    "#999999",
]

SG = ["14", "2", "15", "19", "4"]

stats = json.loads(
    Path(
        "results/statistics/bootstrap_results.json"
    ).read_text()
)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(
        OUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)
    print("Saved:", name)


# ------------------------------------------------
# FIGURE 1: Angular calibration
# ------------------------------------------------

theta = np.load("resources/simpod_theta.npy")
nominal = np.linspace(5, 90, len(theta))

fig, ax = plt.subplots(
    1, 2, figsize=(12, 4.5)
)

ax[0].plot(nominal, nominal, "--",
           color="gray", label="Nominal")
ax[0].plot(nominal, theta,
           color=COLORS[0], label="Reconstructed")

ax[0].set_xlabel("Originally assigned 2theta (deg)")
ax[0].set_ylabel("Reconstructed 2theta (deg)")
ax[0].set_title("Angular-grid reconstruction")
ax[0].legend()

ax[1].plot(
    nominal, nominal-theta,
    color=COLORS[0], linewidth=2
)

ax[1].set_xlabel("Originally assigned 2theta (deg)")
ax[1].set_ylabel("Angular discrepancy (deg)")
ax[1].set_title("Systematic angular error")

i = np.argmax(np.abs(nominal-theta))

ax[1].annotate(
    f"{abs(nominal[i]-theta[i]):.3f} deg",
    (nominal[i], nominal[i]-theta[i]),
    xytext=(55, 2),
    arrowprops={"arrowstyle": "->"},
)

save(fig, "01_angular_grid")


# ------------------------------------------------
# FIGURE 2: Experimental alignment improvement
# ------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

x = np.arange(2)

before = [38.6861, 41.2409]
after = [44.8905, 44.1606]

a = ax.bar(x-.18, before, .36,
           color="gray", label="Original alignment")

b = ax.bar(x+.18, after, .36,
           color=COLORS[0], label="Corrected alignment")

ax.bar_label(a, fmt="%.1f%%")
ax.bar_label(b, fmt="%.1f%%")

ax.axhline(
    37.2263, linestyle="--",
    color="black", label="Dummy baseline"
)

ax.set_xticks(x, ["Original CNN", "Moderate CNN"])
ax.set_ylabel("Experimental accuracy (%)")
ax.set_ylim(0, 60)
ax.legend()
ax.set_title("Effect of angular-grid correction")

save(fig, "02_alignment_improvement")


# ------------------------------------------------
# FIGURE 3: Database storage
# ------------------------------------------------

old_size = json.loads(
    Path("resources/baseline.json").read_text()
)["database_size_bytes"] / 1024**3

new_size = Path(
    "data/dataset.db"
).stat().st_size / 1024**3

fig, ax = plt.subplots(figsize=(6, 4.5))

bars = ax.bar(
    ["Original", "Normalized"],
    [old_size, new_size],
    color=["gray", COLORS[2]],
    width=.55,
)

ax.bar_label(bars, fmt="%.2f GiB")

ax.set_ylim(0, old_size*1.25)
ax.set_ylabel("Database size (GiB)")

reduction = 100*(1-new_size/old_size)

ax.set_title(f"Storage reduction: {reduction:.1f}%")

save(fig, "03_database_size")


# ------------------------------------------------
# FIGURE 4: Leakage impact
# ------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 4.5))

x = np.arange(2)

a = ax.bar(
    x-.18, [88.46, 52.14], .36,
    label="Cross-split duplicate",
    color=COLORS[1],
)

b = ax.bar(
    x+.18, [40.89, 45.42], .36,
    label="Exact-match filtered",
    color=COLORS[0],
)

ax.bar_label(a, fmt="%.1f%%")
ax.bar_label(b, fmt="%.1f%%")

ax.set_xticks(x, ["Original CNN", "Moderate CNN"])
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 110)
ax.legend()
ax.set_title("Impact of exact duplicate leakage")

save(fig, "04_leakage_impact")


# ------------------------------------------------
# FIGURE 5: Learning curves
# ------------------------------------------------

directories = [
    "grouped_original_cnn",
    "grouped_moderate_cnn",
    "grouped_weighted_cnn",
]

fig, axes = plt.subplots(
    3, 3, figsize=(13, 10)
)

for i, directory in enumerate(directories):

    h = json.loads(
        Path(
            f"results/{directory}/"
            "depth_3_width_32_history.json"
        ).read_text()
    )

    epochs = [r["epoch"] for r in h]

    axes[i,0].plot(
        epochs,
        [r["train_accuracy"] for r in h],
        label="Train",
    )
    axes[i,0].plot(
        epochs,
        [r["val_accuracy"] for r in h],
        label="Validation",
    )
    axes[i,0].set_ylim(0, 1)
    axes[i,0].legend()
    axes[i,0].set_ylabel(NAMES[i])

    axes[i,1].plot(
        epochs,
        [r["train_loss"] for r in h],
        label="Train",
    )
    axes[i,1].plot(
        epochs,
        [r["val_loss"] for r in h],
        label="Validation",
    )
    axes[i,1].legend()

    axes[i,2].plot(
        epochs,
        [r["val_macro_f1"] for r in h],
        color=COLORS[i],
    )
    axes[i,2].set_ylim(0, .4)

for j, title in enumerate([
    "Accuracy", "Training / validation loss",
    "Validation macro-F1"
]):
    axes[0,j].set_title(title)
    axes[2,j].set_xlabel("Epoch")

save(fig, "05_learning_curves")


# ------------------------------------------------
# FIGURE 6: Metrics with confidence intervals
# ------------------------------------------------

fig, axes = plt.subplots(
    2, 3, figsize=(14, 7)
)

metrics = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
]

for i, dataset in enumerate(["simpod", "rruff"]):

    for j, metric in enumerate(metrics):

        ax = axes[i,j]

        rows = [
            stats[dataset]["models"][m][metric]
            for m in MODELS
        ]

        values = np.array([
            r["estimate"] for r in rows
        ])

        low = np.array([
            r["lower_95"] for r in rows
        ])

        high = np.array([
            r["upper_95"] for r in rows
        ])

        ax.bar(
            range(4), values,
            color=COLORS,
            yerr=np.maximum(
                np.stack([values-low, high-values]),
                0,
            ),
            capsize=4,
        )

        ax.set_xticks(
            range(4),
            ["Original", "Moderate", "Weighted", "Dummy"],
            rotation=25,
        )

        ax.set_ylim(0, .6)

        ax.set_title(
            metric.replace("_", " ").title()
        )

        if j == 0:
            ax.set_ylabel(dataset.upper())

save(fig, "06_model_comparison_CI")


# ------------------------------------------------
# FIGURE 7: Confusion matrices
# ------------------------------------------------

fig, axes = plt.subplots(
    2, 3, figsize=(13, 8)
)

for i, dataset in enumerate(["simpod", "rruff"]):

    result = json.loads(
        Path(
            f"results/grouped_{dataset}_test/"
            "results.json"
        ).read_text()
    )

    for j, model in enumerate(MODELS[:3]):

        cm = np.array(
            result["models"][model]["confusion_matrix"]
        )

        cm = cm / cm.sum(axis=1, keepdims=True)

        ax = axes[i,j]

        ax.imshow(
            cm, cmap="Blues",
            vmin=0, vmax=1,
        )

        ax.set_xticks(range(5), SG)
        ax.set_yticks(range(5), SG)
        ax.set_title(NAMES[j])

        if i == 1:
            ax.set_xlabel("Predicted space group")

        if j == 0:
            ax.set_ylabel(
                f"{dataset.upper()}\nTrue space group"
            )

        for r in range(5):
            for c in range(5):
                ax.text(
                    c, r,
                    f"{100*cm[r,c]:.0f}",
                    ha="center", va="center",
                    color=(
                        "white" if cm[r,c]>.5
                        else "black"
                    ),
                )

save(fig, "07_confusion_matrices")


# ------------------------------------------------
# FIGURES 8-9: Micro-averaged ROC and PR curves
# ------------------------------------------------

for kind in ["roc", "pr"]:

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    for ax, dataset in zip(
        axes, ["simpod", "rruff"]
    ):

        directory = Path(
            f"results/grouped_{dataset}_test"
        )

        y = np.load(directory / "y_true.npy")
        binary_y = np.eye(5)[y].ravel()

        for model, name, color in zip(
            MODELS[:3], NAMES[:3], COLORS[:3]
        ):

            p = np.load(
                directory / f"{model}_probabilities.npy"
            ).ravel()

            if kind == "roc":

                fpr, tpr, _ = roc_curve(binary_y, p)

                ax.plot(
                    fpr, tpr,
                    color=color,
                    label=f"{name}: {auc(fpr,tpr):.3f}",
                )

            else:

                precision, recall, _ = (
                    precision_recall_curve(binary_y, p)
                )

                ap = average_precision_score(
                    binary_y, p
                )

                ax.plot(
                    recall, precision,
                    color=color,
                    label=f"{name}: {ap:.3f}",
                )

        if kind == "roc":
            ax.plot([0,1], [0,1], "--", color="gray")
            ax.set_xlabel("False positive rate")
            ax.set_ylabel("True positive rate")
        else:
            ax.axhline(.2, linestyle="--", color="gray")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")

        ax.set_title(dataset.upper())
        ax.legend()

    save(
        fig,
        "08_micro_ROC" if kind == "roc"
        else "09_micro_precision_recall"
    )


# ------------------------------------------------
# FIGURE 10: Positive control
# ------------------------------------------------

control = json.loads(
    Path(
        "results/positive_control_cnn/results.json"
    ).read_text()
)

fig, ax = plt.subplots(figsize=(8, 4.5))

values = [
    control["test"]["accuracy"],
    stats["simpod"]["models"]["original_cnn"]
         ["accuracy"]["estimate"],
    stats["rruff"]["models"]["original_cnn"]
         ["accuracy"]["estimate"],
]

bars = ax.bar(
    ["Positive control", "SIMPOD", "RRUFF"],
    np.array(values)*100,
    color=[COLORS[2], COLORS[0], COLORS[0]],
)

ax.bar_label(bars, fmt="%.1f%%")
ax.set_ylim(0, 115)
ax.set_ylabel("Test accuracy (%)")
ax.set_title("Same CNN architecture, different datasets")

save(fig, "10_positive_control")

print("\nALL PRESENTATION FIGURES COMPLETE")
print(OUT.resolve())
