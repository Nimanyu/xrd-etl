import os
import sys
from pathlib import Path

import duckdb
import numpy as np

from mseml.etl_staging import main as build_staging


def configure_db(db):
    db.execute(
        "SET memory_limit = ?",
        [os.environ.get("XRD_DB_MEMORY", "3GB")],
    )

    db.execute(
        "SET threads = ?",
        [int(os.environ.get("XRD_DB_THREADS", "4"))],
    )


def validate(db):

    definitions = {
        row[0] for row in db.execute("""
            SELECT split_name
            FROM split_definitions
        """).fetchall()
    }

    assert "original_row_split" in definitions

    pattern_count = db.execute("""
        SELECT COUNT(*)
        FROM diffraction_patterns
    """).fetchone()[0]

    for split_name in sorted(definitions):

        count, unique_count = db.execute("""
            SELECT
                COUNT(*),
                COUNT(DISTINCT pattern_id)
            FROM splits
            WHERE split_name = ?
        """, [split_name]).fetchone()

        assert count == unique_count == pattern_count, (
            split_name, count, unique_count, pattern_count
        )

        print(
            f"[check] {split_name}: "
            f"{count:,} assignments PASS",
            flush=True,
        )


    expected = {
        "datasets": 2,
        "angular_grids": 2,
        "grid_points": 19324,
        "diffraction_patterns": 19475,
        "intensity_points": 210160624,


    }

    for table, target in expected.items():
        count = db.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        assert count == target, (
            table, count, target
        )

        print(
            f"[check] {table}: {count:,} PASS",
            flush=True,
        )

    # Verify angular grid continuity and ordering.

    invalid_grids = db.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT
                point_index,
                two_theta,
                LAG(two_theta) OVER (
                    PARTITION BY grid_id
                    ORDER BY point_index
                ) AS previous_theta,
                ROW_NUMBER() OVER (
                    PARTITION BY grid_id
                    ORDER BY point_index
                ) - 1 AS expected_index
            FROM grid_points
        )
        WHERE point_index <> expected_index
           OR two_theta <= previous_theta
           OR NOT isfinite(two_theta)
    """).fetchone()[0]

    assert invalid_grids == 0
    print("[check] Grid continuity PASS")

    grid_lengths = dict(db.execute("""
        SELECT grid_id, n_points
        FROM grid_summary
    """).fetchall())

    assert grid_lengths == {
        "simpod_q": 10824,
        "rruff_nominal": 8500,
    }

    print("[check] Grid lengths PASS")

    # Exact validation of all intensity point keys.
    # The bitset counts distinct point indices without
    # constructing a 210-million-entry primary-key index.

    invalid_patterns = db.execute("""
        WITH actual AS (
            SELECT
                pattern_id,
                COUNT(*) AS n,
                MIN(point_index) AS first_idx,
                MAX(point_index) AS last_idx,
                bit_count(
                    bitstring_agg(
                        point_index, 0, 10823
                    )
                ) AS distinct_points
            FROM intensity_points
            GROUP BY pattern_id
        )
        SELECT COUNT(*)
        FROM actual a
        FULL OUTER JOIN diffraction_patterns p
            USING (pattern_id)
        LEFT JOIN grid_summary g
            ON p.grid_id = g.grid_id
        WHERE a.pattern_id IS NULL
           OR p.pattern_id IS NULL
           OR g.n_points IS NULL
           OR a.n <> g.n_points
           OR a.first_idx <> 0
           OR a.last_idx <> g.n_points - 1
           OR a.distinct_points <> g.n_points
    """).fetchone()[0]

    assert invalid_patterns == 0, (
        "Invalid point coverage", invalid_patterns
    )

    print("[check] Intensity key uniqueness PASS")
    print("[check] No orphan intensity records PASS")
    print("[check] Point-index bounds PASS")
    print("[check] Complete pattern coverage PASS")
    print("[check] Angle-intensity matching PASS")

    # Validate labels for the current five-class release.

    invalid_labels = db.execute("""
        SELECT COUNT(*)
        FROM diffraction_patterns
        WHERE spacegroup IS NULL
           OR spacegroup NOT IN (14, 2, 15, 19, 4)
    """).fetchone()[0]

    assert invalid_labels == 0
    print("[check] Space-group labels PASS")

    # Verify simulation / experiment provenance.

    provenance = dict(db.execute("""
        SELECT dataset_id, is_simulated
        FROM datasets
    """).fetchall())

    assert provenance == {
        "simpod": True,
        "rruff": False,
    }

    print("[check] Dataset provenance PASS")

    simulation_counts = dict(db.execute("""
        SELECT d.is_simulated, COUNT(*)
        FROM diffraction_patterns p
        JOIN datasets d USING (dataset_id)
        GROUP BY d.is_simulated
    """).fetchall())

    assert simulation_counts == {
        True: 19201,
        False: 274,
    }

    print("[check] Simulated / experimental counts PASS")

    # Check original partition assignments.

    expected_splits = {
        "train": 13438,
        "val": 2878,
        "test": 2885,
        "experimental": 274,
    }

    actual_splits = dict(db.execute("""
        SELECT partition, COUNT(*)
        FROM patterns
        GROUP BY partition
    """).fetchall())

    assert actual_splits == expected_splits
    print("[check] Partition counts PASS")

    wrong_partitions = db.execute("""
        SELECT COUNT(*)
        FROM patterns p
        JOIN datasets d USING (dataset_id)
        WHERE p.partition IS NULL
           OR (
                d.is_simulated
                AND p.partition = 'experimental'
           )
           OR (
                NOT d.is_simulated
                AND p.partition <> 'experimental'
           )
    """).fetchone()[0]

    assert wrong_partitions == 0
    print("[check] Partition provenance PASS")

    # Ensure expected grid assignment.

    wrong_grids = db.execute("""
        SELECT COUNT(*)
        FROM diffraction_patterns
        WHERE (
            dataset_id = 'simpod'
            AND grid_id <> 'simpod_q'
        )
        OR (
            dataset_id = 'rruff'
            AND grid_id <> 'rruff_nominal'
        )
    """).fetchone()[0]

    assert wrong_grids == 0
    print("[check] Grid assignment PASS")

    print("[check] ALL DATABASE CHECKS PASSED")


def main(output):

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    staging = output.with_name("staging.db")
    temporary = output.with_suffix(".building.db")

    temporary.unlink(missing_ok=True)
    staging.unlink(missing_ok=True)

    print("[ETL] Building staging database", flush=True)
    build_staging(staging)

    print("[ETL] Constructing normalized database",
          flush=True)

    theta_simpod = np.load(
        "resources/simpod_theta.npy"
    )

    theta_rruff = 5 + np.arange(8500) * 0.01

    assert theta_simpod.shape == (10824,)
    assert np.isfinite(theta_simpod).all()
    assert np.all(np.diff(theta_simpod) > 0)

    db = duckdb.connect(str(temporary))

    try:

        configure_db(db)

        db.execute(Path("schema.sql").read_text())

        staging_path = str(staging).replace("'", "''")

        db.execute(
            f"ATTACH '{staging_path}' AS old (READ_ONLY)"
        )

        # Preserve dataset provenance.
        # Numeric wavelengths are left unknown until
        # independently verified.

        db.execute("""
            INSERT INTO datasets (
                dataset_id,
                source_url,
                revision,
                is_simulated,
                radiation,
                wavelength_angstrom
            )
            SELECT
                dataset_id,
                source_url,
                revision,
                is_simulated,
                radiation,
                NULL
            FROM old.datasets
        """)

        # Import shared angular-grid definitions.

        db.executemany("""
            INSERT INTO angular_grids VALUES (?, ?)
        """, [
            (
                "simpod_q",
                "Reconstructed Dans_Diffraction "
                "3.0.0 uniform-Q grid"
            ),
            (
                "rruff_nominal",
                "Nominal uniform two-theta grid; "
                "source calibration unverified"
            ),
        ])

        # Import individual angular coordinates.

        for grid_id, theta in [
            ("simpod_q", theta_simpod),
            ("rruff_nominal", theta_rruff),
        ]:

            db.executemany("""
                INSERT INTO grid_points
                VALUES (?, ?, ?)
            """, [
                (grid_id, i, float(angle))
                for i, angle in enumerate(theta)
            ])

        print("[ETL] Shared angular grids imported")

        # Confirm exactly one label per source pattern.

        invalid_phases = db.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT p.pattern_id
                FROM old.patterns p
                LEFT JOIN old.phases ph
                    USING (pattern_id)
                GROUP BY p.pattern_id
                HAVING COUNT(ph.pattern_id) <> 1
            )
        """).fetchone()[0]

        assert invalid_phases == 0, (
            "Expected one phase per pattern"
        )

        # Validate natural source keys.

        duplicate_sources = db.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT
                    dataset_id,
                    source_file,
                    source_index
                FROM old.patterns
                GROUP BY
                    dataset_id,
                    source_file,
                    source_index
                HAVING COUNT(*) > 1
            )
        """).fetchone()[0]

        assert duplicate_sources == 0, (
            "Duplicate natural source keys",
            duplicate_sources
        )

        # Import diffraction patterns and labels.
        # Do not manufacture structural identities.

        db.execute("""
            INSERT INTO diffraction_patterns (
                pattern_id,
                dataset_id,
                grid_id,
                structure_id,
                source_file,
                source_index,
                spacegroup
            )
            SELECT
                p.pattern_id,
                p.dataset_id,
                CASE
                    WHEN p.dataset_id = 'simpod'
                    THEN 'simpod_q'
                    WHEN p.dataset_id = 'rruff'
                    THEN 'rruff_nominal'
                END,
                NULL,
                p.source_file,
                p.source_index,
                ph.spacegroup
            FROM old.patterns p
            JOIN old.phases ph USING (pattern_id)
        """)

        # Explicitly record the splitting method.
        # This is NOT a structure-grouped split.

        db.execute("""
            INSERT INTO split_definitions VALUES (
                'original_row_split',
                'Stratified synthetic row split;
                 separate experimental dataset',
                'row_level',
                42,
                'Original submission partitions.
                 Structural independence not established.
                 Previously examined test data.'
            )
        """)

        db.execute("""
            INSERT INTO splits
            SELECT
                pattern_id,
                'original_row_split',
                partition
            FROM old.patterns
        """)

        # Verify source array lengths before unnesting.

        invalid_lengths = db.execute("""
            SELECT COUNT(*)
            FROM old.patterns
            WHERE len(intensities) IS NULL
               OR len(intensities) <>
                   CASE
                       WHEN dataset_id = 'simpod'
                       THEN 10824
                       WHEN dataset_id = 'rruff'
                       THEN 8500
                   END
        """).fetchone()[0]

        assert invalid_lengths == 0

        # Import scalar intensity values.

        for partition in [
            "train", "val", "test", "experimental"
        ]:

            print(
                f"[ETL] Importing {partition}",
                flush=True
            )

            db.execute("""
                INSERT INTO intensity_points
                SELECT
                    pattern_id,
                    generate_subscripts(intensities, 1) - 1,
                    unnest(intensities)
                FROM old.patterns
                WHERE partition = ?
            """, [partition])

        validate(db)

        db.execute("CHECKPOINT")

    finally:

        db.close()

    # Publish only after successful validation.

    temporary.replace(output)
    staging.unlink()

    print("[ETL] NORMALIZED DATABASE COMPLETE")
    print("[ETL] Saved to:", output)
    print(
        "[ETL] Size:",
        round(output.stat().st_size / 1024**3, 3),
        "GiB"
    )


if __name__ == "__main__":
    main(sys.argv[1])
