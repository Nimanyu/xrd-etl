from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from safetensors.numpy import load_file
from sklearn.decomposition import PCA
from umap import UMAP

SEED = 42
SPACE_GROUPS = [14, 2, 15, 19, 4]
INPUT = Path("data/inputs")
OUTPUT = Path("results")

OUTPUT.mkdir(exist_ok=True)

rng = np.random.default_rng(SEED)

# Load database-derived model inputs.
train = load_file(INPUT / "train.safetensors")
exp = load_file(INPUT / "experimental.safetensors")

X = train["intensity"]
y = train["label"]

Xe = exp["intensity"]
ye = exp["label"]

theta = train["two_theta"][0]

# Sample up to 500 training patterns per class.
indices = []

for c in range(5):
    idx = np.flatnonzero(y == c)
    indices.extend(
        rng.choice(
            idx,
            size=min(500, len(idx)),
            replace=False,
        )
    )

Xs = X[indices]
ys = y[indices]

print("SIMPOD samples:", len(Xs), flush=True)
print("RRUFF samples:", len(Xe), flush=True)


def plot_embedding(Zs, Ze, method, xlabel, ylabel):

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    # Left: colored by space group.
    for c, sg in enumerate(SPACE_GROUPS):

        axes[0].scatter(
            Zs[ys == c, 0],
            Zs[ys == c, 1],
            s=9, alpha=0.45,
            color=f"C{c}",
            label=f"SG {sg}",
        )

        axes[0].scatter(
            Ze[ye == c, 0],
            Ze[ye == c, 1],
            s=22, alpha=0.85,
            color=f"C{c}",
            marker="x",
        )

    axes[0].set_title(
        "Space groups\nCircles: SIMPOD; crosses: RRUFF"
    )

    # Right: colored by dataset.
    axes[1].scatter(
        Zs[:, 0], Zs[:, 1],
        s=9, alpha=0.4,
        label="SIMPOD training",
    )

    axes[1].scatter(
        Ze[:, 0], Ze[:, 1],
        s=22, alpha=0.85,
        marker="x",
        label="Experimental RRUFF",
    )

    axes[1].set_title("Simulated vs experimental")

    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=9)

    fig.suptitle(method)
    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"{method.lower()}.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)


# PCA: linear dimensionality reduction.
print("Computing PCA...", flush=True)

pca = PCA(
    n_components=2,
    random_state=SEED,
)

Zs = pca.fit_transform(Xs)
Ze = pca.transform(Xe)

variance = pca.explained_variance_ratio_ * 100

plot_embedding(
    Zs, Ze, "PCA",
    f"PC1 ({variance[0]:.1f}% variance)",
    f"PC2 ({variance[1]:.1f}% variance)",
)

# UMAP: nonlinear dimensionality reduction.
print("Computing UMAP...", flush=True)

reducer = UMAP(
    n_components=2,
    n_neighbors=15,
    min_dist=0.1,
    metric="euclidean",
    random_state=SEED,
    n_jobs=1,
)

Zs = reducer.fit_transform(Xs)
Ze = reducer.transform(Xe)

plot_embedding(
    Zs, Ze, "UMAP",
    "UMAP 1", "UMAP 2",
)


print("PCA and UMAP figures generated.")
