import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def main():

    results = json.loads(
        Path("results/results.json").read_text()
    )

    models = [
        "dummy",
        "original_cnn",
        "moderate_cnn",
    ]

    names = [
        "Dummy",
        "Original CNN",
        "Regularized CNN",
    ]

    metrics = {
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced accuracy",
        "macro_f1": "Macro-F1",
        "loss": "Cross-entropy loss",
    }

    fig, axes = plt.subplots(
        2, 2, figsize=(10, 7)
    )

    x = np.arange(len(models))

    for ax, (metric, title) in zip(
        axes.flat, metrics.items()
    ):

        simpod = [
            results["simpod"]["results"][m][metric]
            for m in models
        ]

        rruff = [
            results["rruff"]["results"][m][metric]
            for m in models
        ]

        ax.bar(
            x - 0.18, simpod, 0.36,
            label="SIMPOD"
        )

        ax.bar(
            x + 0.18, rruff, 0.36,
            label="RRUFF"
        )

        ax.set_xticks(x, names, fontsize=9)
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.2)

        if metric != "loss":
            ax.set_ylim(0, 0.6)

    fig.tight_layout()

    fig.savefig(
        "results/model_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Model comparison figure saved.")


if __name__ == "__main__":
    main()
