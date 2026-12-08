import sys
from pathlib import Path

# Reuse the original evaluator's architecture,
# preprocessing and evaluation metrics.

source = Path(
    "scripts/evaluate_simpod.py"
).read_text()

dataset = sys.argv[1] if len(sys.argv) > 1 else "simpod"

assert dataset in ["simpod", "rruff"]

if dataset == "simpod":
    data_dir = "data/simpod_grouped"
    output_dir = "results/grouped_simpod_test"
    factor = 8
else:
    data_dir = "data/rruff_corrected"
    output_dir = "results/grouped_rruff_test"
    factor = 1

source = source.replace(
    'DATA_DIR = Path("data/simpod")',
    f'DATA_DIR = Path("{data_dir}")',
)

source = source.replace(
    'OUTPUT_DIR = Path("results/final_simpod_test")',
    f'OUTPUT_DIR = Path("{output_dir}")',
)

source = source.replace(
    "DOWNSAMPLE_FACTOR = 8",
    f"DOWNSAMPLE_FACTOR = {factor}",
)

source = source.replace(
    "CPU_THREADS = 6",
    "CPU_THREADS = 12",
)

# Always derive selected epochs from training history.

models = '''
def model_config(directory, moderate):
    directory = Path(directory)

    history = json.loads(
        (directory /
         "depth_3_width_32_history.json").read_text()
    )

    best = history[0]

    for row in history[1:]:
        if row["val_macro_f1"] > best["val_macro_f1"] + 1e-5:
            best = row

    return {
        "checkpoint":
            directory / "depth_3_width_32.pt",
        "epoch": best["epoch"],
        "width": 32,
        "head_width": 64 if moderate else 128,
        "dropout": 0.30 if moderate else 0.15,
        "batch_norm": moderate,
    }


MODELS = {
    "original_cnn": model_config(
        "results/grouped_original_cnn",
        False,
    ),
    "moderate_cnn": model_config(
        "results/grouped_moderate_cnn",
        True,
    ),
    "weighted_cnn": model_config(
        "results/grouped_weighted_cnn",
        True,
    ),
}

for name, config in MODELS.items():
    print(
        name,
        "selected epoch:",
        config["epoch"],
        "checkpoint:",
        config["checkpoint"],
    )
'''

start = source.index("MODELS = {")
end = source.index("results = {}", start)

source = source[:start] + models + "\n" + source[end:]

# Both dummy classifiers must use the grouped
# training distribution, not experimental labels.

source = source.replace(
    'np.load(DATA_DIR / "y_train.npy")',
    'np.load("data/simpod_grouped/y_train.npy")',
)

# The corrected RRUFF metadata may not contain
# every field expected by the SIMPOD evaluator.

source = source.replace(
    'metadata["source"]',
    'metadata.get("source", "Corrected experimental RRUFF")',
)

# Remove the original plotting section because
# its layout may assume only two CNN models.

source = source[:source.index("results = {}")] + """
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

results = {}

for name, config in MODELS.items():
    print("\\nEvaluating:", name)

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

    metrics, pred, probs = evaluate(model)

    metrics["selected_epoch"] = config["epoch"]
    results[name] = metrics

    np.save(
        OUTPUT_DIR / f"{name}_predictions.npy",
        pred,
    )

    np.save(
        OUTPUT_DIR / f"{name}_probabilities.npy",
        probs,
    )

# Majority-class baseline from grouped training.

train_labels = np.load(
    "data/simpod_grouped/y_train.npy"
)

prior = np.bincount(
    train_labels,
    minlength=N_CLASS,
).astype(float)

prior /= prior.sum()

dummy_probs = np.broadcast_to(
    prior, (len(y_test), N_CLASS)
).copy()

dummy_pred = dummy_probs.argmax(axis=1)

dummy_metrics = calculate_metrics(
    y_test, dummy_pred
)

dummy_metrics["loss"] = float(
    -np.log(
        dummy_probs[np.arange(len(y_test)), y_test]
    ).mean()
)

dummy_metrics["mean_confidence"] = float(prior.max())

results["dummy"] = dummy_metrics

np.save(
    OUTPUT_DIR / "dummy_predictions.npy",
    dummy_pred,
)

np.save(
    OUTPUT_DIR / "dummy_probabilities.npy",
    dummy_probs,
)

np.save(OUTPUT_DIR / "y_true.npy", y_test)

# Compute ROC-AUC and average precision using
# predicted probabilities for all five classes.

for name, metrics in results.items():
    probs = np.load(
        OUTPUT_DIR / f"{name}_probabilities.npy"
    )

    binary_y = np.eye(N_CLASS)[y_test]

    metrics["macro_roc_auc"] = float(
        roc_auc_score(
            binary_y,
            probs,
            average="macro",
        )
    )

    metrics["macro_average_precision"] = float(
        average_precision_score(
            binary_y,
            probs,
            average="macro",
        )
    )

    print("\\n" + "=" * 65)
    print(name)
    print("=" * 65)

    for key in [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "loss",
        "macro_roc_auc",
        "macro_average_precision",
        "mean_confidence",
        "mean_incorrect_confidence",
    ]:
        if key in metrics:
            print(f"{key:30s}: {metrics[key]:.4f}")

    print("\\nPer-class recall:")

    for sg, row in metrics["per_class"].items():
        print(
            f"SG {sg:>3s}: "
            f"{row['recall']:.4f} "
            f"(N={row['support']})"
        )

    print(
        "Confusion matrix:",
        metrics["confusion_matrix"],
    )

# Store numerical results and provenance.

summary = {
    "dataset": metadata.get("source", "XRD"),
    "n_samples": len(y_test),
    "n_features": N_FEATURES,
    "class_to_space_group": CLASS_TO_SG,
    "models": results,
}

(OUTPUT_DIR / "results.json").write_text(
    json.dumps(summary, indent=2)
)

print("\\nRESULTS SAVED TO:", OUTPUT_DIR)
"""

exec(compile(source, "grouped_evaluator", "exec"))
