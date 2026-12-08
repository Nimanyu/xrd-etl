
import json
from pathlib import Path

import numpy as np

SEED = 42
N_FEATURES = 1353
N_CLASS = 5

OUTPUT_DIR = Path("data/positive_control")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(SEED)
angles = np.linspace(5, 90, N_FEATURES)

# Deliberately distinguishable artificial peak families.
# These are NOT actual crystallographic space groups.
PEAKS = [
    [25, 42, 65],
    [30, 48, 72],
    [18, 38, 58],
    [35, 55, 80],
    [22, 50, 85],
]

SPLITS = {
    "train": 400,
    "val": 100,
    "test": 100,
}


def generate_pattern(cls):
    intensity = np.zeros(N_FEATURES)

    for peak in PEAKS[cls]:
        position = peak + rng.normal(0, 0.15)
        height = rng.uniform(0.2, 1.0)
        width = rng.uniform(0.1, 0.4)

        intensity += height * np.exp(
            -0.5 * ((angles - position) / width)**2
        )

    # Random background and measurement noise.
    intensity += rng.uniform(0, 0.02)
    intensity += rng.normal(0, 0.02, N_FEATURES)

    intensity = np.clip(intensity, 0, None)
    intensity /= intensity.max()

    return intensity.astype(np.float32)


for split, n_per_class in SPLITS.items():

    X = []
    y = []

    for cls in range(N_CLASS):
        for _ in range(n_per_class):
            X.append(generate_pattern(cls))
            y.append(cls)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)

    order = rng.permutation(len(y))
    X = X[order]
    y = y[order]

    np.save(OUTPUT_DIR / f"X_{split}.npy", X)
    np.save(OUTPUT_DIR / f"y_{split}.npy", y)

    print(f"{split}: X={X.shape}, y={y.shape}")


metadata = {
    "source": "Artificial Gaussian peak positive control",
    "n_class": N_CLASS,
    "n_features": N_FEATURES,
    "random_seed": SEED,
    "class_to_space_group": {
        str(i): i + 1
        for i in range(N_CLASS)
    },
    "class_counts": {
        str(i + 1): {
            **SPLITS,
            "total": sum(SPLITS.values()),
        }
        for i in range(N_CLASS)
    },
    "notes": "Artificial class IDs, not real space groups.",
}

with (OUTPUT_DIR / "metadata.json").open("w") as f:
    json.dump(metadata, f, indent=2)

print("\nPositive-control dataset ready.")

