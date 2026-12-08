
import json
from collections import Counter
from pathlib import Path

import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

N_CLASS = 5
RANDOM_SEED = 42

TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

INPUT_CSV = Path.home() / "Downloads/Structures_Test.csv"
OUTPUT_DIR = Path("data/simpod")

EXPECTED_FEATURES = 10824


# ============================================================
# COUNT SPACE GROUPS
# ============================================================

def count_space_groups(path):
    counts = Counter()
    invalid = 0

    with path.open("rb") as f:
        header = next(f).strip().split(b",")

        if header[-1] != b"SG":
            raise ValueError("Expected SG as the last CSV column")

        n_features = len(header) - 1

        if n_features != EXPECTED_FEATURES:
            raise ValueError(
                f"Expected {EXPECTED_FEATURES} features, "
                f"found {n_features}"
            )

        for line in f:
            try:
                sg_value = float(line.rsplit(b",", 1)[-1])
                sg = int(sg_value)

                if sg_value == sg and 1 <= sg <= 230:
                    counts[sg] += 1
                else:
                    invalid += 1

            except (ValueError, OverflowError):
                invalid += 1

    return counts, invalid


# ============================================================
# CREATE STRATIFIED SPLIT ASSIGNMENTS
# ============================================================

def create_assignments(selected_groups, counts, rng):
    assignments = {}
    split_counts = {}

    for sg in selected_groups:
        n = counts[sg]

        n_train = int(n * TRAIN_FRACTION)
        n_val = int(n * VAL_FRACTION)
        n_test = n - n_train - n_val

        if min(n_train, n_val, n_test) < 1:
            raise ValueError(
                f"Space group {sg} has too few patterns "
                "for a 3-way split"
            )

        labels = np.concatenate([
            np.zeros(n_train, dtype=np.uint8),
            np.ones(n_val, dtype=np.uint8),
            np.full(n_test, 2, dtype=np.uint8),
        ])

        rng.shuffle(labels)

        assignments[sg] = labels
        split_counts[sg] = {
            "train": n_train,
            "val": n_val,
            "test": n_test,
        }

    return assignments, split_counts


# ============================================================
# PREPARE DATASET
# ============================================================

def main():
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(INPUT_CSV)

    if not np.isclose(
        TRAIN_FRACTION + VAL_FRACTION + TEST_FRACTION,
        1.0,
    ):
        raise ValueError("Split fractions must sum to 1")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Counting space groups...", flush=True)

    counts, invalid_count = count_space_groups(INPUT_CSV)

    if not 1 <= N_CLASS <= len(counts):
        raise ValueError(
            f"N_CLASS must be between 1 and {len(counts)}"
        )

    # Sort by descending frequency, then SG number.
    selected_groups = sorted(
        counts,
        key=lambda sg: (-counts[sg], sg),
    )[:N_CLASS]

    sg_to_class = {
        sg: index
        for index, sg in enumerate(selected_groups)
    }

    rng = np.random.default_rng(RANDOM_SEED)

    assignments, split_counts = create_assignments(
        selected_groups, counts, rng
    )

    totals = {
        split: sum(c[split] for c in split_counts.values())
        for split in ("train", "val", "test")
    }

    print("\nSelected space groups:")
    print("Class | SG | Total | Train | Val | Test")
    print("-" * 48)

    for sg in selected_groups:
        c = split_counts[sg]
        print(
            f"{sg_to_class[sg]:5d} | "
            f"{sg:2d} | "
            f"{counts[sg]:5d} | "
            f"{c['train']:5d} | "
            f"{c['val']:3d} | "
            f"{c['test']:4d}"
        )

    print("\nCreating memory-mapped NumPy arrays...")

    datasets = {}
    targets = {}
    positions = {}

    for split in ("train", "val", "test"):
        n = totals[split]

        datasets[split] = np.lib.format.open_memmap(
            OUTPUT_DIR / f"X_{split}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(n, EXPECTED_FEATURES),
        )

        targets[split] = np.lib.format.open_memmap(
            OUTPUT_DIR / f"y_{split}.npy",
            mode="w+",
            dtype=np.int64,
            shape=(n,),
        )

        positions[split] = 0

    split_names = ("train", "val", "test")
    seen_per_group = Counter()
    processed = 0

    print("\nReading and splitting CSV...", flush=True)

    with INPUT_CSV.open("rb") as f:
        next(f)  # Skip header

        for row_number, line in enumerate(f, start=2):
            try:
                sg_value = float(line.rsplit(b",", 1)[-1])
                sg = int(sg_value)

                if sg_value != sg:
                    continue

            except (ValueError, OverflowError):
                continue

            if sg not in sg_to_class:
                continue

            values = np.fromstring(
                line.decode("utf-8"),
                sep=",",
                dtype=np.float32,
            )

            if len(values) != EXPECTED_FEATURES + 1:
                raise ValueError(
                    f"CSV row {row_number}: "
                    f"expected {EXPECTED_FEATURES + 1} values, "
                    f"found {len(values)}"
                )

            x = values[:-1]

            if not np.all(np.isfinite(x)):
                raise ValueError(
                    f"Non-finite intensity in CSV row {row_number}"
                )

            if np.any(x < 0):
                raise ValueError(
                    f"Negative intensity in CSV row {row_number}"
                )

            occurrence = seen_per_group[sg]
            split_id = assignments[sg][occurrence]
            split = split_names[int(split_id)]

            pos = positions[split]

            datasets[split][pos] = x
            targets[split][pos] = sg_to_class[sg]

            positions[split] += 1
            seen_per_group[sg] += 1
            processed += 1

            if processed % 2000 == 0:
                print(
                    f"Processed {processed:,} selected patterns",
                    flush=True,
                )

    for split in split_names:
        if positions[split] != totals[split]:
            raise RuntimeError(
                f"{split}: expected {totals[split]} rows, "
                f"wrote {positions[split]}"
            )

        datasets[split].flush()
        targets[split].flush()

    metadata = {
        "source": INPUT_CSV.name,
        "n_class": N_CLASS,
        "n_features": EXPECTED_FEATURES,
        "random_seed": RANDOM_SEED,
        "split_method": "stratified random row split",
        "train_fraction": TRAIN_FRACTION,
        "val_fraction": VAL_FRACTION,
        "test_fraction": TEST_FRACTION,
        "selected_space_groups": selected_groups,
        "class_to_space_group": {
            str(index): sg
            for sg, index in sg_to_class.items()
        },
        "space_group_to_class": {
            str(sg): index
            for sg, index in sg_to_class.items()
        },
        "class_counts": {
            str(sg): {
                "total": counts[sg],
                **split_counts[sg],
            }
            for sg in selected_groups
        },
        "split_totals": totals,
        "invalid_label_rows": invalid_count,
        "notes": [
            "Custom split of the SIMPOD authors' test CSV.",
            "Not the original SIMPOD benchmark split.",
            "Structure IDs unavailable; related structures may "
            "occur across splits.",
            "Diffraction angle calibration not yet verified.",
        ],
    }

    with (OUTPUT_DIR / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    print("\n====================================")
    print("Dataset preparation complete")
    print("====================================")

    for split in split_names:
        print(
            f"{split:5s}: "
            f"{totals[split]:,} patterns, "
            f"{EXPECTED_FEATURES} features"
        )

    print(f"\nOutput directory: {OUTPUT_DIR.resolve()}")
    print("Metadata: metadata.json")


if __name__ == "__main__":
    main()
