import os
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import torch
from safetensors.torch import save_file


# ============================================================
# CONFIGURATION
# ============================================================

SPACE_GROUPS = [14, 2, 15, 19, 4]

SG_TO_CLASS = {
    sg: i for i, sg in enumerate(SPACE_GROUPS)
}

N_FEATURES = 10824
DOWNSAMPLE_FACTOR = 8
SEED = 42
BATCH_SIZE = 256

SIMPOD_OUTPUT = Path("data/simpod")
RRUFF_OUTPUT = Path("data/rruff_prepared")

SIMPOD_SOURCE = Path("data/source/simpod")


# ============================================================
# EXTRACT PATTERNS FROM DATABASE
# ============================================================

def extract_partition(db, partition, n_features):

    n = db.execute(
        """
        SELECT COUNT(*)
        FROM patterns
        WHERE partition = ? AND spacegroup IS NOT NULL
        """,
        [partition],
    ).fetchone()[0]

    X = np.empty((n, n_features), dtype=np.float32)
    y = np.empty(n, dtype=np.int64)

    cursor = db.execute(
        """
        SELECT
            p.pattern_id,
            (
        SELECT list(pp.intensity ORDER BY pp.point_index)
        FROM intensity_points pp
        WHERE pp.pattern_id = p.pattern_id
    ),
            p.spacegroup
        FROM patterns p
        WHERE p.partition = ? AND p.spacegroup IS NOT NULL
        ORDER BY CASE WHEN p.dataset_id = 'rruff' THEN p.source_file ELSE p.pattern_id END
        """,
        [partition],
    )

    ids = []
    start = 0

    while rows := cursor.fetchmany(BATCH_SIZE):

        stop = start + len(rows)

        X[start:stop] = np.asarray(
            [row[1] for row in rows],
            dtype=np.float32,
        )

        y[start:stop] = [
            SG_TO_CLASS[row[2]] for row in rows
        ]

        ids.extend(row[0] for row in rows)

        start = stop

    assert start == n
    assert len(set(ids)) == n
    assert np.isfinite(X).all()

    print(f"[tensors] {partition}: {X.shape}")

    return X, y, ids


# ============================================================
# PREPROCESSING
# ============================================================

def pool_and_normalize(X):

    X = X.reshape(
        len(X), -1, DOWNSAMPLE_FACTOR
    ).mean(axis=2)

    X /= np.maximum(
        X.max(axis=1, keepdims=True),
        1e-8,
    )

    return np.ascontiguousarray(X, dtype=np.float32)


def interpolate_rruff(X, source_theta, target_theta):

    interpolated = np.empty(
        (len(X), len(target_theta)),
        dtype=np.float32,
    )

    for i, row in enumerate(X):

        interpolated[i] = np.interp(
            target_theta,
            source_theta,
            row,
        ).astype(np.float32)

    return interpolated


# ============================================================
# SAFETENSOR EXPORT
# ============================================================

def export_safetensors(
    path,
    X,
    y,
    theta,
    group_ids,
    is_train,
):

    n = len(X)

    if is_train:

        rng = np.random.default_rng(SEED)

        folds = np.empty(n, dtype=np.int64)

        order = rng.permutation(n)

        folds[order] = np.arange(n) % 5

    else:

        folds = np.full(n, -1, dtype=np.int64)

    data = {
        "intensity": torch.from_numpy(
            np.ascontiguousarray(X)
        ),

        "two_theta": torch.from_numpy(
            np.broadcast_to(
                theta.astype(np.float32),
                X.shape,
            ).copy()
        ),

        "mask": torch.ones(
            X.shape,
            dtype=torch.bool,
        ),

        "group_id": torch.tensor(
            group_ids,
            dtype=torch.int64,
        ),

        "cv_fold": torch.from_numpy(folds),

        "label": torch.from_numpy(
            y.astype(np.int64)
        ),
    }

    save_file(
        data,
        str(path),
        metadata={
            "class_to_space_group": json.dumps(
                dict(enumerate(SPACE_GROUPS))
            ),
            "angular_grid": "SIMPOD 3.0.0 uniform-Q pooled grid",
        },
    )

    print(f"[tensors] Saved {path}")


# ============================================================
# MAIN
# ============================================================

def main(db_path, output_dir):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    SIMPOD_OUTPUT.mkdir(
        parents=True, exist_ok=True
    )

    RRUFF_OUTPUT.mkdir(
        parents=True, exist_ok=True
    )

    db = duckdb.connect(
        str(db_path),
        read_only=True,
    )

    db.execute(
    "SET memory_limit = ?",
    [os.environ.get("XRD_DB_MEMORY", "3GB")]
)

    def load_grid(grid_id):
        rows = db.execute(
            """
            SELECT two_theta
            FROM grid_points
            WHERE grid_id = ?
            ORDER BY point_index
            """,
            [grid_id],
        ).fetchall()

        return np.asarray(
            [row[0] for row in rows],
            dtype=np.float64,
        )

    theta_simpod = load_grid("simpod_q")
    theta_rruff = load_grid("rruff_nominal")

    assert theta_simpod.shape == (10824,)
    assert theta_rruff.shape == (8500,)

    assert np.all(np.diff(theta_simpod) > 0)
    assert np.all(np.diff(theta_rruff) > 0)

    theta_pooled = theta_simpod.reshape(
        -1, DOWNSAMPLE_FACTOR
    ).mean(axis=1)

    pooled = {}
    labels = {}
    groups = {}

    offset = 0

    # --------------------------------------------------------
    # SIMPOD: preserve original full-resolution arrays
    # --------------------------------------------------------

    for partition in ["train", "val", "test"]:

        X, y, ids = extract_partition(
            db,
            partition,
            N_FEATURES,
        )

        np.save(
            SIMPOD_OUTPUT / f"X_{partition}.npy",
            X,
        )

        np.save(
            SIMPOD_OUTPUT / f"y_{partition}.npy",
            y,
        )

        # Confirm exact agreement with original source files.

        source_X = np.load(
            SIMPOD_SOURCE / f"X_{partition}.npy",
            mmap_mode="r",
        )

        source_y = np.load(
            SIMPOD_SOURCE / f"y_{partition}.npy"
        )

        assert np.array_equal(y, source_y)

        for start in range(0, len(X), BATCH_SIZE):

            stop = start + BATCH_SIZE

            assert np.array_equal(
                X[start:stop],
                source_X[start:stop],
            )

        print(
            f"[tensors] {partition}: "
            "exact source agreement PASS"
        )

        pooled[partition] = pool_and_normalize(X)
        labels[partition] = y

        groups[partition] = np.arange(
            offset,
            offset + len(y),
            dtype=np.int64,
        )

        offset += len(y)

        del X, source_X

    metadata = json.loads(
        (SIMPOD_SOURCE / "metadata.json").read_text()
    )

    with (SIMPOD_OUTPUT / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    # --------------------------------------------------------
    # Experimental RRUFF
    # --------------------------------------------------------

    X, y, ids = extract_partition(
        db,
        "experimental",
        len(theta_rruff),
    )

    X = interpolate_rruff(
        X,
        theta_rruff,
        theta_simpod,
    )

    X = pool_and_normalize(X)

    np.save(RRUFF_OUTPUT / "X_test.npy", X)
    np.save(RRUFF_OUTPUT / "y_test.npy", y)

    np.save(
        RRUFF_OUTPUT / "two_theta.npy",
        theta_pooled,
    )

    rruff_metadata = {
        "source": "AGI-init/XRDs experimental RRUFF",
        "repository_revision":
            "94ab78472f014a43489c928c692823d7b8d179d5",
        "n_samples": len(y),
        "n_class": len(SPACE_GROUPS),
        "n_features": X.shape[1],
        "class_to_space_group": dict(
            enumerate(SPACE_GROUPS)
        ),
        "downsampling_factor": DOWNSAMPLE_FACTOR,
        "normalization": "per-pattern maximum",
        "target_grid": "Reconstructed Dans_Diffraction 3.0.0 uniform-Q grid",
        "interpolation": "linear with endpoint fill",
        "pattern_ids": ids,
    }

    with (RRUFF_OUTPUT / "metadata.json").open("w") as f:
        json.dump(rruff_metadata, f, indent=2)

    pooled["experimental"] = X
    labels["experimental"] = y

    groups["experimental"] = np.arange(
        offset,
        offset + len(y),
        dtype=np.int64,
    )

    # --------------------------------------------------------
    # Export separate SafeTensor partitions
    # --------------------------------------------------------

    for partition in pooled:

        export_safetensors(
            output_dir / f"{partition}.safetensors",
            pooled[partition],
            labels[partition],
            theta_pooled,
            groups[partition],
            is_train=(partition == "train"),
        )

    # --------------------------------------------------------
    # Combined evaluation file for course compatibility
    # --------------------------------------------------------

    eval_partitions = [
        "val",
        "test",
        "experimental",
    ]

    export_safetensors(
        output_dir / "eval.safetensors",
        np.concatenate([
            pooled[p] for p in eval_partitions
        ]),
        np.concatenate([
            labels[p] for p in eval_partitions
        ]),
        theta_pooled,
        np.concatenate([
            groups[p] for p in eval_partitions
        ]),
        is_train=False,
    )

    db.close()

    print("\n" + "=" * 60)
    print("TENSOR GENERATION COMPLETE")
    print("=" * 60)

    for partition in pooled:
        print(partition, pooled[partition].shape)

    print("Total patterns:",
          sum(len(x) for x in pooled.values()))


if __name__ == "__main__":

    main(
        sys.argv[1],
        sys.argv[2],
    )
