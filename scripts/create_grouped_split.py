import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

SOURCE = Path("data/source/simpod")
OUTPUT = Path("data/simpod_grouped")
OUTPUT.mkdir(parents=True, exist_ok=True)

SEED = 42
SPACE_GROUPS = [14, 2, 15, 19, 4]
PARTITIONS = ["train", "val", "test"]

# Load the original full-resolution dataset.

X = np.concatenate([
    np.load(SOURCE / f"X_{p}.npy")
    for p in PARTITIONS
])

y = np.concatenate([
    np.load(SOURCE / f"y_{p}.npy")
    for p in PARTITIONS
])

assert X.shape == (19201, 10824)
assert y.shape == (19201,)

print("Dataset:", X.shape)

# Generate exact intensity hashes.

hashes = np.array([
    hashlib.sha256(
        np.ascontiguousarray(
            row, dtype=np.float32
        ).tobytes()
    ).hexdigest()
    for row in X
])

unique_hashes, groups = np.unique(
    hashes, return_inverse=True
)

print("Unique groups:", len(unique_hashes))

# Twenty folds allow a 70/15/15 split:
# 14 folds training, 3 validation, 3 testing.

splitter = StratifiedGroupKFold(
    n_splits=20,
    shuffle=True,
    random_state=SEED,
)

folds = np.full(len(y), -1, dtype=np.int64)

for fold, (_, indices) in enumerate(
    splitter.split(
        np.zeros(len(y)), y, groups
    )
):
    folds[indices] = fold

assert np.all(folds >= 0)

indices = {
    "train": np.flatnonzero(folds < 14),
    "val": np.flatnonzero(
        (folds >= 14) & (folds < 17)
    ),
    "test": np.flatnonzero(folds >= 17),
}

# Validate group independence.

group_sets = {
    p: set(groups[idx])
    for p, idx in indices.items()
}

assert not (
    group_sets["train"] & group_sets["val"]
)
assert not (
    group_sets["train"] & group_sets["test"]
)
assert not (
    group_sets["val"] & group_sets["test"]
)

assert sum(map(len, indices.values())) == len(y)

print("Cross-partition exact duplicates: ZERO")

metadata = json.loads(
    (SOURCE / "metadata.json").read_text()
)

metadata["source"] = (
    str(metadata["source"])
    + " - exact-hash grouped split"
)

metadata["split_method"] = "StratifiedGroupKFold"
metadata["grouping_method"] = "SHA256 intensity hash"
metadata["random_seed"] = SEED
metadata["structure_independence_established"] = False
metadata["partition_counts"] = {}
metadata["grouped_class_counts"] = {}

for partition, idx in indices.items():

    np.save(OUTPUT / f"X_{partition}.npy", X[idx])
    np.save(OUTPUT / f"y_{partition}.npy", y[idx])
    np.save(OUTPUT / f"groups_{partition}.npy", groups[idx])
    np.save(OUTPUT / f"indices_{partition}.npy", idx)

    counts = {
        str(sg): int((y[idx] == i).sum())
        for i, sg in enumerate(SPACE_GROUPS)
    }

    assert all(counts.values()), "Missing class"

    metadata["partition_counts"][partition] = len(idx)
    metadata["grouped_class_counts"][partition] = counts

    print(
        f"\n{partition}: {len(idx):,} patterns "
        f"({100 * len(idx) / len(y):.2f}%)"
    )

    print("Class counts:", counts)

np.save(OUTPUT / "all_hashes.npy", hashes)
np.save(OUTPUT / "all_groups.npy", groups)
np.save(OUTPUT / "all_folds.npy", folds)

(OUTPUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nGROUPED SPLIT COMPLETE")
print("Exact duplicate leakage: eliminated")
print("Structural independence: unverified")
print("Saved to:", OUTPUT)
