
import json
import subprocess
from pathlib import Path
from collections import Counter

import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

REPO = Path("data/AGI-XRDs")

SOURCE = REPO / "Data/Generated/XRDs_RRUFF"

OUTPUT = Path("data/rruff_prepared")
OUTPUT.mkdir(parents=True, exist_ok=True)

SPACE_GROUPS = [14, 2, 15, 19, 4]

SG_TO_CLASS = {
    sg: i for i, sg in enumerate(SPACE_GROUPS)
}

N_SIMPOD_POINTS = 10824
DOWNSAMPLE_FACTOR = 8

# Nominal physical grids based on published settings.

theta_rruff = 5.0 + np.arange(8500) * 0.01

theta_simpod = np.linspace(
    5.0, 90.0, N_SIMPOD_POINTS
)

theta_pooled = theta_simpod.reshape(
    -1, DOWNSAMPLE_FACTOR
).mean(axis=1)

# ============================================================
# EXTRACT AND PREPROCESS EXPERIMENTAL PATTERNS
# ============================================================

X = []
y = []
records = []
counts = Counter()
skipped = Counter()

files = sorted(SOURCE.glob("*.npy"))

print("Available patterns:", len(files))

for path in files:

    # Object arrays from the AGI-XRDs repository.
    obj = np.load(path, allow_pickle=True).item()

    sg = int(obj["labels230"]) + 1

    if sg not in SG_TO_CLASS:
        continue

    intensity = np.asarray(
        obj["features"],
        dtype=np.float32,
    ).flatten()

    if len(intensity) != len(theta_rruff):
        skipped["invalid_shape"] += 1
        continue

    if not np.isfinite(intensity).all():
        skipped["invalid_values"] += 1
        continue

    if intensity.max() <= 0:
        skipped["zero_intensity"] += 1
        continue

    # Interpolate onto nominal SIMPOD angular grid.
    # The final 0.01 degree uses endpoint intensity.

    intensity = np.interp(
        theta_simpod,
        theta_rruff,
        intensity,
    ).astype(np.float32)

    # Match SIMPOD training preprocessing.

    intensity = intensity.reshape(
        -1, DOWNSAMPLE_FACTOR
    ).mean(axis=1)

    intensity /= max(
        float(intensity.max()), 1e-8
    )

    X.append(intensity)
    y.append(SG_TO_CLASS[sg])

    records.append({
        "file": path.name,
        "space_group": sg,
        "class_index": SG_TO_CLASS[sg],
    })

    counts[sg] += 1

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y, dtype=np.int64)

assert X.ndim == 2
assert X.shape[1] == 1353
assert len(X) == len(y)

# ============================================================
# SAVE DATA
# ============================================================

np.save(OUTPUT / "X_test.npy", X)
np.save(OUTPUT / "y_test.npy", y)
np.save(OUTPUT / "two_theta.npy", theta_pooled)

revision = subprocess.check_output(
    ["git", "-C", str(REPO), "rev-parse", "HEAD"],
    text=True,
).strip()

metadata = {
    "source": "AGI-init/XRDs experimental RRUFF",
    "repository": "https://github.com/AGI-init/XRDs",
    "repository_revision": revision,
    "n_samples": len(y),
    "n_class": len(SPACE_GROUPS),
    "n_features": X.shape[1],
    "class_to_space_group": {
        i: sg for i, sg in enumerate(SPACE_GROUPS)
    },
    "class_counts": dict(counts),
    "skipped": dict(skipped),
    "source_angle_min": 5.0,
    "source_angle_max": 89.99,
    "source_angle_step": 0.01,
    "target_angle_min": 5.0,
    "target_angle_max": 90.0,
    "target_grid": "nominal uniform SIMPOD grid",
    "interpolation": "linear with endpoint fill",
    "downsampling_factor": DOWNSAMPLE_FACTOR,
    "normalization": "per-pattern maximum",
    "label_source": "published labels230 + 1",
    "radiation": "Cu K-alpha",
    "records": records,
}

with (OUTPUT / "metadata.json").open("w") as f:
    json.dump(metadata, f, indent=2)

# ============================================================
# SUMMARY
# ============================================================

print("\nPREPARED EXPERIMENTAL DATASET")
print("=" * 50)

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Intensity minimum:", X.min())
print("Intensity maximum:", X.max())

for sg in SPACE_GROUPS:
    print(f"SG {sg:3d}: {counts[sg]}")

print("\nSkipped:", dict(skipped))
print("Repository revision:", revision)
print("Saved to:", OUTPUT.resolve())

