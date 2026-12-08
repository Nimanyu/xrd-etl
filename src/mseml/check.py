import sys
from pathlib import Path

import duckdb
import numpy as np
import torch

from safetensors.torch import load_file
from mseml.etl import validate

EXPECTED = {
    "train": 13438,
    "val": 2878,
    "test": 2885,
    "experimental": 274,
}

GROUPED_EXPECTED = {
    "train": 13443,
    "val": 2878,
    "test": 2880,
    "experimental": 274,
}


def main(
    db_path="data/dataset.db",
    input_dir="data/inputs",
):
    torch.set_num_threads(8)

    db = duckdb.connect(
        db_path,
        read_only=True,
    )

    try:
        db.execute("SET memory_limit = '12GB'")
        db.execute("SET threads = 8")

        validate(db)

        datasets = dict(db.execute("""
            SELECT dataset_id, is_simulated
            FROM datasets
        """).fetchall())

        assert datasets == {
            "simpod": True,
            "rruff": False,
        }

        print("[check] Dataset provenance PASS")

        theta = np.asarray([
            row[0]
            for row in db.execute("""
                SELECT two_theta
                FROM grid_points
                WHERE grid_id = 'simpod_q'
                ORDER BY point_index
            """).fetchall()
        ])

        assert theta.shape == (10824,)

        grouped_counts = dict(db.execute("""
            SELECT partition, COUNT(*)
            FROM splits
            WHERE split_name = 'hash_grouped_split'
            GROUP BY partition
        """).fetchall())

        if grouped_counts:
            assert grouped_counts == GROUPED_EXPECTED
            print("[check] Grouped assignments PASS")
        else:
            print(
                "[check] WARNING: "
                "Grouped assignments not installed"
            )

    finally:
        db.close()

    expected_theta = torch.from_numpy(
        theta.reshape(-1, 8)
        .mean(axis=1)
        .astype(np.float32)
    )

    input_dir = Path(input_dir)

    all_groups = set()

    for partition, n in EXPECTED.items():

        data = load_file(str(
            input_dir /
            f"{partition}.safetensors"
        ))

        X = data["intensity"]
        angles = data["two_theta"]
        labels = data["label"]

        assert X.shape == (n, 1353)
        assert angles.shape == X.shape
        assert data["mask"].shape == X.shape
        assert labels.shape == (n,)

        assert torch.isfinite(X).all()
        assert torch.isfinite(angles).all()

        assert torch.equal(
            angles,
            expected_theta.expand_as(angles)
        )

        assert torch.all(
            (labels >= 0) & (labels < 5)
        )

        assert torch.allclose(
            X.max(dim=1).values,
            torch.ones(n),
            atol=1e-6,
        )

        groups = set(data["group_id"].tolist())

        assert len(groups) == n
        assert not (all_groups & groups)

        all_groups.update(groups)

        print(f"[check] {partition} tensors PASS")

    assert len(all_groups) == 19475

    print("[check] Correct angular coordinates PASS")
    print("[check] Unique row identifiers PASS")
    print("[check] Structural independence unverified")
    print("[check] ALL CHECKS PASSED")


if __name__ == "__main__":
    main(*sys.argv[1:])
