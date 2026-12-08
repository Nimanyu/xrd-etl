import json
from pathlib import Path

import numpy as np

SEED = 42
N_BOOTSTRAP = 2000
N_CLASS = 5

rng = np.random.default_rng(SEED)

OUTPUT = Path("results/statistics")
OUTPUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    "original_cnn",
    "moderate_cnn",
    "weighted_cnn",
    "dummy",
]


def metrics(y, pred):
    cm = np.bincount(
        N_CLASS * y + pred,
        minlength=N_CLASS ** 2,
    ).reshape(N_CLASS, N_CLASS)

    tp = np.diag(cm)
    actual = cm.sum(axis=1)
    predicted = cm.sum(axis=0)

    recall = np.divide(
        tp, actual,
        out=np.zeros(N_CLASS),
        where=actual > 0,
    )

    f1 = np.divide(
        2 * tp, actual + predicted,
        out=np.zeros(N_CLASS),
        where=(actual + predicted) > 0,
    )

    return np.array([
        tp.sum() / cm.sum(),
        recall.mean(),
        f1.mean(),
    ])


summary = {}

for dataset in ["simpod", "rruff"]:

    directory = Path(
        f"results/grouped_{dataset}_test"
    )

    y = np.load(directory / "y_true.npy")

    predictions = {
        model: np.load(
            directory / f"{model}_predictions.npy"
        ).reshape(-1)
        for model in MODELS
    }

    if dataset == "simpod":
        groups = np.load(
            "data/simpod_grouped/groups_test.npy"
        )

        assert len(groups) == len(y)

        units = [
            np.flatnonzero(groups == g)
            for g in np.unique(groups)
        ]

        method = "Class-stratified exact-hash group bootstrap"

    else:
        units = [
            np.array([i])
            for i in range(len(y))
        ]

        method = "Class-stratified sample bootstrap"

    unit_classes = []

    for unit in units:
        assert len(np.unique(y[unit])) == 1
        unit_classes.append(y[unit[0]])

    unit_classes = np.asarray(unit_classes)

    strata = [
        np.flatnonzero(unit_classes == c)
        for c in range(N_CLASS)
    ]

    distributions = {
        model: [] for model in MODELS
    }

    for _ in range(N_BOOTSTRAP):

        selected = np.concatenate([
            rng.choice(
                stratum,
                size=len(stratum),
                replace=True,
            )
            for stratum in strata
        ])

        idx = np.concatenate([
            units[i] for i in selected
        ])

        for model in MODELS:
            distributions[model].append(
                metrics(
                    y[idx],
                    predictions[model][idx],
                )
            )

    summary[dataset] = {
        "method": method,
        "n_bootstrap": N_BOOTSTRAP,
        "models": {},
    }

    print("\n" + "=" * 65)
    print(dataset.upper())
    print(method)
    print("=" * 65)

    for model in MODELS:

        samples = np.asarray(
            distributions[model]
        )

        observed = metrics(
            y, predictions[model]
        )

        low, high = np.percentile(
            samples, [2.5, 97.5], axis=0
        )

        record = {}

        print("\n", model)

        for i, name in enumerate([
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
        ]):
            record[name] = {
                "estimate": float(observed[i]),
                "lower_95": float(low[i]),
                "upper_95": float(high[i]),
            }

            print(
                f"{name:22s}: {observed[i]:.4f}"
                f" [{low[i]:.4f}, {high[i]:.4f}]"
            )

        summary[dataset]["models"][model] = record

    # Paired bootstrap comparison with the dummy.
    summary[dataset]["paired_vs_dummy"] = {}

    for model in MODELS[:-1]:

        delta = (
            np.asarray(distributions[model])
            - np.asarray(distributions["dummy"])
        )

        observed_delta = (
            metrics(y, predictions[model])
            - metrics(y, predictions["dummy"])
        )

        low, high = np.percentile(
            delta, [2.5, 97.5], axis=0
        )

        summary[dataset]["paired_vs_dummy"][model] = {
            name: {
                "estimate": float(observed_delta[i]),
                "lower_95": float(low[i]),
                "upper_95": float(high[i]),
            }
            for i, name in enumerate([
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
            ])
        }

(OUTPUT / "bootstrap_results.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nSTATISTICAL ANALYSIS COMPLETE")
