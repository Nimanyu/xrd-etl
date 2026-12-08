from pathlib import Path

import duckdb
import torch
from safetensors.torch import load_file

EXPECTED = {
    "train": 13438,
    "val": 2878,
    "test": 2885,
    "experimental": 274,
}


def main():

    db = duckdb.connect(
        "data/dataset.db",
        read_only=True,
    )

    db.execute("SET memory_limit = '3GB'")

    counts = dict(db.execute("""
        SELECT partition, COUNT(*)
        FROM patterns
        GROUP BY partition
    """).fetchall())

    assert counts == EXPECTED

    n_points = db.execute("""
        SELECT COUNT(*) FROM pattern_points
    """).fetchone()[0]

    assert n_points == 210160624

    n_phases = db.execute("""
        SELECT COUNT(*) FROM phases
    """).fetchone()[0]

    assert n_phases == 19475

    print("[check] Database counts PASS", flush=True)

    invalid = db.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT pattern_id
            FROM pattern_points
            GROUP BY pattern_id
            HAVING COUNT(*) != COUNT(DISTINCT point_index)
        )
    """).fetchone()[0]

    assert invalid == 0

    print("[check] Diffraction-point key uniqueness PASS", flush=True)

    orphan_points = db.execute("""
        SELECT COUNT(*)
        FROM pattern_points pp
        ANTI JOIN patterns p USING (pattern_id)
    """).fetchone()[0]

    assert orphan_points == 0

    print("[check] Referential integrity PASS", flush=True)

    db.close()

    all_groups = set()

    for partition, n in EXPECTED.items():

        path = Path("data/inputs") / (
            f"{partition}.safetensors"
        )

        data = load_file(str(path))

        assert data["intensity"].shape == (n, 1353)
        assert data["two_theta"].shape == (n, 1353)
        assert data["mask"].shape == (n, 1353)
        assert data["label"].shape == (n,)

        assert torch.isfinite(data["intensity"]).all()
        assert torch.isfinite(data["two_theta"]).all()

        assert torch.all(
            (data["label"] >= 0)
            & (data["label"] < 5)
        )

        groups = set(data["group_id"].tolist())

        assert len(groups) == n
        assert not (all_groups & groups)

        all_groups.update(groups)

        print(f"[check] {partition}: PASS", flush=True)

    assert len(all_groups) == 19475

    print("[check] No pattern-ID overlap between partitions")
    print("[check] ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
