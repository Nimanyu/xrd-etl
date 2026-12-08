import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


SOURCE = Path("data/source/simpod")
OUTPUT = Path("results/leakage_audit")
OUTPUT.mkdir(parents=True, exist_ok=True)

records = defaultdict(list)
counts = {}

for partition in ["train", "val", "test"]:

    X = np.load(
        SOURCE / f"X_{partition}.npy",
        mmap_mode="r",
    )

    y = np.load(
        SOURCE / f"y_{partition}.npy"
    )

    assert len(X) == len(y)

    counts[partition] = len(X)

    for i, row in enumerate(X):

        row = np.asarray(
            row, dtype="<f4"
        ).copy()

        # Treat positive and negative zero identically.
        row[row == 0] = 0

        digest = hashlib.sha256(
            row.tobytes()
        ).hexdigest()

        records[digest].append({
            "partition": partition,
            "source_index": i,
            "class_index": int(y[i]),
        })

    print(f"[audit] {partition}: {len(X):,}")

duplicates = {
    h: rows
    for h, rows in records.items()
    if len(rows) > 1
}

cross_split = {
    h: rows
    for h, rows in duplicates.items()
    if len({
        r["partition"] for r in rows
    }) > 1
}

conflicting_labels = {
    h: rows
    for h, rows in duplicates.items()
    if len({
        r["class_index"] for r in rows
    }) > 1
}

affected = Counter(
    r["partition"]
    for rows in cross_split.values()
    for r in rows
)

summary = {
    "method": "SHA256 of full-resolution float32 intensities",
    "partition_counts": counts,
    "total_patterns": sum(counts.values()),
    "unique_pattern_hashes": len(records),
    "duplicate_groups": len(duplicates),
    "cross_split_duplicate_groups": len(cross_split),
    "conflicting_label_groups": len(conflicting_labels),
    "affected_patterns_by_partition": dict(affected),
    "structure_independence_established": False,
    "near_duplicate_detection_performed": False,
}

(OUTPUT / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

(OUTPUT / "cross_split_duplicates.json").write_text(
    json.dumps(cross_split, indent=2)
)

(OUTPUT / "conflicting_labels.json").write_text(
    json.dumps(conflicting_labels, indent=2)
)

print("\nLEAKAGE AUDIT")
print(json.dumps(summary, indent=2))

if cross_split:
    print("\nWARNING: Exact cross-split duplicates found.")
else:
    print("\nNo exact cross-split duplicates detected.")

print(
    "Near-duplicate and structural leakage "
    "remain unverified."
)
