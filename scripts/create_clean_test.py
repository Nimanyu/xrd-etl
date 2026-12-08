import hashlib
import json
from pathlib import Path

import numpy as np

SOURCE = Path("data/simpod")
OUTPUT = Path("data/leakage_audit")
OUTPUT.mkdir(parents=True, exist_ok=True)


def hash_pattern(row):
    return hashlib.sha256(
        np.ascontiguousarray(
            row, dtype=np.float32
        ).tobytes()
    ).digest()


hashes = {}

for partition in ["train", "val", "test"]:
    X = np.load(
        SOURCE / f"X_{partition}.npy",
        mmap_mode="r",
    )

    hashes[partition] = [
        hash_pattern(row) for row in X
    ]

    print(
        f"[audit] {partition}: "
        f"{len(X):,} patterns"
    )

train_hashes = set(hashes["train"])
val_hashes = set(hashes["val"])

test_hashes = hashes["test"]

overlap_train = np.array([
    h in train_hashes for h in test_hashes
])

overlap_val = np.array([
    h in val_hashes for h in test_hashes
])

contaminated = overlap_train | overlap_val
clean = ~contaminated

X_test = np.load(
    SOURCE / "X_test.npy",
    mmap_mode="r",
)

y_test = np.load(
    SOURCE / "y_test.npy"
)

np.save(
    OUTPUT / "clean_test_mask.npy",
    clean,
)

np.save(
    OUTPUT / "X_test.npy",
    X_test[clean],
)

np.save(
    OUTPUT / "y_test.npy",
    y_test[clean],
)

summary = {
    "original_test_size": len(test_hashes),
    "overlap_with_train": int(overlap_train.sum()),
    "overlap_with_val": int(overlap_val.sum()),
    "overlap_with_both": int(
        (overlap_train & overlap_val).sum()
    ),
    "contaminated_test_size": int(
        contaminated.sum()
    ),
    "clean_test_size": int(clean.sum()),
    "clean_class_counts": {
        str(sg): int(
            (y_test[clean] == i).sum()
        )
        for i, sg in enumerate(
            [14, 2, 15, 19, 4]
        )
    },
}

(OUTPUT / "metadata.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nCLEAN TEST SUBSET")
print(json.dumps(summary, indent=2))

print("\nSaved to:", OUTPUT)
