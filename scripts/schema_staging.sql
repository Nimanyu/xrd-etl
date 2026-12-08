CREATE TABLE datasets (
    dataset_id VARCHAR PRIMARY KEY,
    source_url VARCHAR NOT NULL,
    revision VARCHAR NOT NULL,
    is_simulated BOOLEAN NOT NULL,
    radiation VARCHAR
);

CREATE TABLE angular_grids (
    grid_id VARCHAR PRIMARY KEY,
    two_theta DOUBLE[] NOT NULL,
    description VARCHAR NOT NULL
);

CREATE TABLE patterns (
    pattern_id VARCHAR PRIMARY KEY,
    dataset_id VARCHAR NOT NULL REFERENCES datasets(dataset_id),
    grid_id VARCHAR NOT NULL REFERENCES angular_grids(grid_id),
    partition VARCHAR NOT NULL
        CHECK (partition IN ('train', 'val', 'test', 'experimental')),
    source_index INTEGER NOT NULL,
    source_file VARCHAR NOT NULL,
    intensities FLOAT[] NOT NULL,
    UNIQUE (dataset_id, partition, source_index)
);

CREATE TABLE phases (
    pattern_id VARCHAR REFERENCES patterns(pattern_id),
    phase_index INTEGER NOT NULL,
    spacegroup INTEGER NOT NULL CHECK (spacegroup BETWEEN 1 AND 230),
    PRIMARY KEY (pattern_id, phase_index)
);

CREATE VIEW pattern_points AS
SELECT
    p.pattern_id,
    generate_subscripts(p.intensities, 1) - 1 AS point_index,
    unnest(g.two_theta) AS two_theta,
    unnest(p.intensities) AS intensity
FROM patterns p
JOIN angular_grids g USING (grid_id);

CREATE VIEW pattern_summary AS
SELECT
    p.pattern_id,
    p.dataset_id,
    p.partition,
    p.source_index,
    ph.spacegroup,
    len(p.intensities) AS n_points
FROM patterns p
JOIN phases ph USING (pattern_id);
