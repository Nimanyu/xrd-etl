
import json
import sys
from pathlib import Path
from collections import Counter

import duckdb
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

SOURCE_DIR = Path("data/source")

SIMPOD_DIR = SOURCE_DIR / "simpod"

RRUFF_DIR = (
    SOURCE_DIR
    / "AGI-XRDs/Data/Generated/XRDs_RRUFF"
)

SIMPOD_REVISION = (
    "9a991c45368d7a49edc2f0c0ae69827d23a03d8c"
)

RRUFF_REVISION = (
    "94ab78472f014a43489c928c692823d7b8d179d5"
)

SCHEMA_PATH = Path("scripts/schema_staging.sql")

BATCH_SIZE = 256

EXPECTED_SPACE_GROUPS = [14, 2, 15, 19, 4]


# ============================================================
# DATABASE INSERTION
# ============================================================

def insert_batch(db, patterns, phases):

    db.executemany(
        """
        INSERT INTO patterns
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        patterns,
    )

    db.executemany(
        """
        INSERT INTO phases
        VALUES (?, ?, ?)
        """,
        phases,
    )


# ============================================================
# SIMPOD ETL
# ============================================================

def load_simpod(db):

    print("\n[ETL] Loading SIMPOD", flush=True)

    with (SIMPOD_DIR / "metadata.json").open() as f:
        metadata = json.load(f)

    class_to_sg = {
        int(k): int(v)
        for k, v in
        metadata["class_to_space_group"].items()
    }

    assert list(class_to_sg.values()) == EXPECTED_SPACE_GROUPS

    db.execute(
        """
        INSERT INTO datasets
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            "simpod",
            "https://huggingface.co/datasets/nimanyuj/simpod-five-class",
            SIMPOD_REVISION,
            True,
            "Cu K-alpha, nominal wavelength 1.5406 Angstrom",
        ],
    )

    n_features = int(metadata["n_features"])

    theta = np.linspace(
        5.0, 90.0, n_features
    )

    db.execute(
        """
        INSERT INTO angular_grids
        VALUES (?, ?, ?)
        """,
        [
            "simpod_native",
            theta.tolist(),
            "Nominal uniform 5-90 degree SIMPOD grid; "
            "exact endpoint calibration unverified",
        ],
    )

    for partition in ["train", "val", "test"]:

        X = np.load(
            SIMPOD_DIR / f"X_{partition}.npy",
            mmap_mode="r",
            allow_pickle=False,
        )

        y = np.load(
            SIMPOD_DIR / f"y_{partition}.npy",
            allow_pickle=False,
        )

        assert X.shape == (len(y), n_features)

        assert len(y) == metadata["split_totals"][partition]

        print(
            f"[ETL] SIMPOD {partition}: {X.shape}",
            flush=True,
        )

        counts = Counter()

        for start in range(0, len(y), BATCH_SIZE):

            stop = min(start + BATCH_SIZE, len(y))

            patterns = []
            phases = []

            batch = np.asarray(
                X[start:stop],
                dtype=np.float32,
            )

            if not np.isfinite(batch).all():
                raise ValueError(
                    f"Nonfinite SIMPOD values in {partition}"
                )

            for j, intensity in enumerate(batch):

                i = start + j

                sg = class_to_sg[int(y[i])]

                pattern_id = f"simpod_{partition}_{i:06d}"

                patterns.append((
                    pattern_id,
                    "simpod",
                    "simpod_native",
                    partition,
                    i,
                    f"X_{partition}.npy",
                    intensity.tolist(),
                ))

                phases.append((
                    pattern_id,
                    0,
                    sg,
                ))

                counts[sg] += 1

            insert_batch(db, patterns, phases)

            if stop % 2048 == 0 or stop == len(y):

                print(
                    f"  Inserted {stop:,}/{len(y):,}",
                    flush=True,
                )

        print("  Class counts:", dict(counts))


# ============================================================
# RRUFF ETL
# ============================================================

def load_rruff(db):

    print("\n[ETL] Loading experimental RRUFF", flush=True)

    db.execute(
        """
        INSERT INTO datasets
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            "rruff",
            "https://github.com/AGI-init/XRDs",
            RRUFF_REVISION,
            False,
            "Cu K-alpha, reported experimental radiation",
        ],
    )

    theta = 5.0 + np.arange(8500) * 0.01

    db.execute(
        """
        INSERT INTO angular_grids
        VALUES (?, ?, ?)
        """,
        [
            "rruff_native",
            theta.tolist(),
            "5.00-89.99 degrees, inferred from "
            "published preprocessing convention",
        ],
    )

    patterns = []
    phases = []

    counts = Counter()

    files = sorted(RRUFF_DIR.glob("*.npy"))

    assert len(files) == 908

    for path in files:

        # Only load these object arrays from the pinned
        # AGI-XRDs source repository.

        obj = np.load(
            path,
            allow_pickle=True,
        ).item()

        sg = int(obj["labels230"]) + 1

        if sg not in EXPECTED_SPACE_GROUPS:
            continue

        intensity = np.asarray(
            obj["features"],
            dtype=np.float32,
        ).flatten()

        if intensity.shape != (8500,):
            raise ValueError(f"Invalid shape: {path}")

        if not np.isfinite(intensity).all():
            raise ValueError(f"Nonfinite values: {path}")

        if intensity.max() <= 0:
            raise ValueError(f"Empty pattern: {path}")

        index = int(path.stem)

        pattern_id = f"rruff_{index:06d}"

        patterns.append((
            pattern_id,
            "rruff",
            "rruff_native",
            "experimental",
            index,
            path.name,
            intensity.tolist(),
        ))

        phases.append((
            pattern_id,
            0,
            sg,
        ))

        counts[sg] += 1

    insert_batch(db, patterns, phases)

    assert sum(counts.values()) == 274

    print("[ETL] RRUFF patterns:", sum(counts.values()))
    print("[ETL] RRUFF classes:", dict(counts))


# ============================================================
# VALIDATE DATABASE
# ============================================================

def validate(db):

    print("\n[ETL] Database summary")
    print("=" * 60)

    rows = db.execute(
        """
        SELECT dataset_id, partition, COUNT(*)
        FROM patterns
        GROUP BY dataset_id, partition
        ORDER BY dataset_id, partition
        """
    ).fetchall()

    for row in rows:
        print(row)

    expected = {
        "train": 13438,
        "val": 2878,
        "test": 2885,
        "experimental": 274,
    }

    actual = dict(
        db.execute(
            """
            SELECT partition, COUNT(*)
            FROM patterns
            GROUP BY partition
            """
        ).fetchall()
    )

    assert actual == expected, actual

    invalid = db.execute(
        """
        SELECT COUNT(*)
        FROM patterns p
        JOIN angular_grids g USING (grid_id)
        WHERE len(p.intensities) != len(g.two_theta)
        """
    ).fetchone()[0]

    assert invalid == 0

    n_patterns = db.execute(
        "SELECT COUNT(*) FROM patterns"
    ).fetchone()[0]

    n_phases = db.execute(
        "SELECT COUNT(*) FROM phases"
    ).fetchone()[0]

    assert n_patterns == n_phases == 19475

    print("\n[ETL] Total patterns:", n_patterns)
    print("[ETL] Validation PASS")


# ============================================================
# MAIN
# ============================================================

def main(db_path):

    db_path = Path(db_path)

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = db_path.with_suffix(".building.db")

    if temporary.exists():
        temporary.unlink()

    db = duckdb.connect(str(temporary))

    try:

        db.execute("SET memory_limit = '3GB'")
        db.execute("SET threads = 4")

        db.execute(SCHEMA_PATH.read_text())

        db.execute("BEGIN TRANSACTION")

        load_simpod(db)
        load_rruff(db)
        validate(db)

        db.execute("COMMIT")
        db.execute("CHECKPOINT")

    finally:

        db.close()

    # Replace the previous database only after success.

    temporary.replace(db_path)

    print("\n[ETL] Database saved:", db_path)

    print(
        "[ETL] Database size:",
        round(db_path.stat().st_size / 1024**2, 2),
        "MiB",
    )


if __name__ == "__main__":

    output = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "data/dataset.db"
    )

    main(output)
