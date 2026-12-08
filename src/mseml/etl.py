import sys
from pathlib import Path

import duckdb

from mseml.etl_staging import main as build_staging


def main(output):

    output = Path(output)
    staging = output.with_name("staging.db")
    temporary = output.with_suffix(".building.db")

    temporary.unlink(missing_ok=True)
    staging.unlink(missing_ok=True)

    print("[ETL] Building staging database", flush=True)

    build_staging(staging)

    print("[ETL] Normalizing database", flush=True)

    db = duckdb.connect(str(temporary))

    try:
        db.execute("SET memory_limit = '3GB'")
        db.execute("SET threads = 4")

        db.execute(Path("schema.sql").read_text())

        db.execute(
            f"ATTACH '{staging}' AS old (READ_ONLY)"
        )

        db.execute("""
            INSERT INTO datasets
            SELECT * FROM old.datasets
        """)

        db.execute("""
            INSERT INTO patterns
            SELECT pattern_id, dataset_id, partition,
                   source_index, source_file
            FROM old.patterns
        """)

        db.execute("""
            INSERT INTO phases
            SELECT * FROM old.phases
        """)

        for partition in [
            "train", "val", "test", "experimental"
        ]:
            print(
                f"[ETL] Normalizing {partition}",
                flush=True,
            )

            db.execute("""
                INSERT INTO pattern_points
                SELECT
                    p.pattern_id,
                    generate_subscripts(p.intensities, 1) - 1,
                    unnest(g.two_theta),
                    unnest(p.intensities)
                FROM old.patterns p
                JOIN old.angular_grids g USING (grid_id)
                WHERE p.partition = ?
            """, [partition])

        n = db.execute(
            "SELECT COUNT(*) FROM patterns"
        ).fetchone()[0]

        points = db.execute(
            "SELECT COUNT(*) FROM pattern_points"
        ).fetchone()[0]

        assert n == 19475
        assert points == 210160624

        db.execute("CHECKPOINT")

    finally:
        db.close()

    temporary.replace(output)
    staging.unlink()

    print("[ETL] Patterns:", n, flush=True)
    print("[ETL] Diffraction points:", points, flush=True)
    print("[ETL] Normalized database complete", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
