import sys
import hashlib
from pathlib import Path

import duckdb
import numpy as np

DB = Path(
    sys.argv[1] if len(sys.argv) > 1
    else "data/dataset_v2.db"
)

SOURCE = Path("data/source/simpod")
GROUPED = Path("data/simpod_grouped")

SPLIT_NAME = "hash_grouped_split"

PARTITIONS = ["train", "val", "test"]
SPACE_GROUPS = [14, 2, 15, 19, 4]


def main():
    db = duckdb.connect(str(DB))

    try:
        pattern_ids = []
        source_labels = []

        # Reconstruct the exact concatenation order
        # used by create_grouped_split.py.

        for partition in PARTITIONS:

            y = np.load(
                SOURCE / f"y_{partition}.npy"
            )

            rows = db.execute("""
                SELECT
                    pattern_id,
                    source_index,
                    spacegroup
                FROM patterns
                WHERE dataset_id = 'simpod'
                  AND partition = ?
                  AND source_file = ?
                ORDER BY source_index
            """, [
                partition,
                f"X_{partition}.npy"
            ]).fetchall()

            assert len(rows) == len(y)

            for i, (pid, idx, sg) in enumerate(rows):
                assert idx == i
                assert sg == SPACE_GROUPS[int(y[i])]

                pattern_ids.append(pid)
                source_labels.append(int(y[i]))

            print(
                f"[split] Source mapping "
                f"{partition}: PASS"
            )

        assert len(pattern_ids) == 19201
        assert len(set(pattern_ids)) == 19201

        source_labels = np.asarray(source_labels)

        hashes = np.load(
            GROUPED / "all_hashes.npy"
        )

        assignments = []
        hash_sets = {}
        all_indices = []

        for partition in PARTITIONS:

            indices = np.load(
                GROUPED / f"indices_{partition}.npy"
            )

            labels = np.load(
                GROUPED / f"y_{partition}.npy"
            )

            X = np.load(
                GROUPED / f"X_{partition}.npy",
                mmap_mode="r",
            )

            assert np.array_equal(
                labels,
                source_labels[indices],
            )

            assert len(X) == len(indices)

            for row, idx in zip(X, indices):

                digest = hashlib.sha256(
                    np.ascontiguousarray(
                        row, dtype=np.float32
                    ).tobytes()
                ).hexdigest()

                assert digest == hashes[idx]

                assignments.append((
                    pattern_ids[idx],
                    SPLIT_NAME,
                    partition,
                ))

            hash_sets[partition] = set(
                hashes[indices]
            )

            all_indices.extend(indices.tolist())

            print(
                f"[split] {partition}: "
                f"{len(indices):,} verified"
            )

        assert sorted(all_indices) == list(
            range(19201)
        )

        for i, a in enumerate(PARTITIONS):
            for b in PARTITIONS[i + 1:]:
                assert not (
                    hash_sets[a] & hash_sets[b]
                )

        print(
            "[split] Cross-partition "
            "exact duplicate groups: ZERO"
        )

        experimental = db.execute("""
            SELECT pattern_id
            FROM diffraction_patterns
            WHERE dataset_id = 'rruff'
        """).fetchall()

        assert len(experimental) == 274

        assignments.extend([
            (pid, SPLIT_NAME, "experimental")
            for (pid,) in experimental
        ])

        assert len(assignments) == 19475

        db.execute("BEGIN TRANSACTION")

        try:
            existing = db.execute("""
                SELECT COUNT(*)
                FROM split_definitions
                WHERE split_name = ?
            """, [SPLIT_NAME]).fetchone()[0]

            if not existing:
                db.execute("""
                    INSERT INTO split_definitions
                    VALUES (?, ?, ?, ?, ?)
                """, [
                    SPLIT_NAME,
                    "StratifiedGroupKFold; 20 folds",
                    "SHA256 full-resolution intensity",
                    42,
                    "70/15/15 synthetic split; "
                    "experimental RRUFF unchanged. "
                    "Exact duplicate leakage prevented. "
                    "Structural independence unverified."
                ])

            db.execute("""
                DELETE FROM splits
                WHERE split_name = ?
            """, [SPLIT_NAME])

            db.executemany("""
                INSERT INTO splits
                VALUES (?, ?, ?)
            """, assignments)

            counts = dict(db.execute("""
                SELECT partition, COUNT(*)
                FROM splits
                WHERE split_name = ?
                GROUP BY partition
            """, [SPLIT_NAME]).fetchall())

            assert counts == {
                "train": 13443,
                "val": 2878,
                "test": 2880,
                "experimental": 274,
            }

            db.execute("COMMIT")

        except Exception:
            db.execute("ROLLBACK")
            raise

        db.execute("CHECKPOINT")

        print("\nALL DATABASE PARTITIONS")

        for row in db.execute("""
            SELECT
                split_name,
                partition,
                COUNT(*)
            FROM splits
            GROUP BY split_name, partition
            ORDER BY split_name, partition
        """).fetchall():
            print(row)

        print("\nGROUPED SPLIT IMPORT COMPLETE")

    finally:
        db.close()


if __name__ == "__main__":
    main()
