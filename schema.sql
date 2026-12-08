CREATE TABLE datasets (
    dataset_id VARCHAR PRIMARY KEY,
    source_url VARCHAR NOT NULL,
    revision VARCHAR NOT NULL,
    is_simulated BOOLEAN NOT NULL,
    radiation VARCHAR,
    wavelength_angstrom DOUBLE
        CHECK (
            wavelength_angstrom > 0
            AND isfinite(wavelength_angstrom)
        )
);

CREATE TABLE angular_grids (
    grid_id VARCHAR PRIMARY KEY,
    description VARCHAR NOT NULL
);

CREATE TABLE grid_points (
    grid_id VARCHAR NOT NULL
        REFERENCES angular_grids(grid_id),
    point_index INTEGER NOT NULL
        CHECK (point_index >= 0),
    two_theta DOUBLE NOT NULL
        CHECK (two_theta BETWEEN 0 AND 180),
    PRIMARY KEY (grid_id, point_index)
);

CREATE TABLE structures (
    structure_id VARCHAR PRIMARY KEY,
    source_ref VARCHAR NOT NULL UNIQUE,
    contributor VARCHAR
);

CREATE TABLE diffraction_patterns (
    pattern_id VARCHAR PRIMARY KEY,
    dataset_id VARCHAR NOT NULL
        REFERENCES datasets(dataset_id),
    grid_id VARCHAR NOT NULL
        REFERENCES angular_grids(grid_id),
    structure_id VARCHAR
        REFERENCES structures(structure_id),
    source_file VARCHAR NOT NULL,
    source_index INTEGER NOT NULL
        CHECK (source_index >= 0),
    spacegroup INTEGER
        CHECK (spacegroup BETWEEN 1 AND 230),

    UNIQUE (dataset_id, source_file, source_index)
);

-- Logical composite key: (pattern_id, point_index).
-- Uniqueness, reference validity and complete grid
-- coverage are enforced by ETL validation.
-- Avoid a physical index over 210 million records.

CREATE TABLE intensity_points (
    pattern_id VARCHAR NOT NULL,
    point_index INTEGER NOT NULL
        CHECK (point_index >= 0),
    intensity FLOAT NOT NULL
        CHECK (isfinite(intensity))
);

CREATE TABLE split_definitions (
    split_name VARCHAR PRIMARY KEY,
    split_method VARCHAR NOT NULL,
    grouping_method VARCHAR NOT NULL,
    random_seed INTEGER,
    description VARCHAR NOT NULL
);

CREATE TABLE splits (
    pattern_id VARCHAR NOT NULL
        REFERENCES diffraction_patterns(pattern_id),
    split_name VARCHAR NOT NULL
        REFERENCES split_definitions(split_name),
    partition VARCHAR NOT NULL
        CHECK (
            partition IN (
                'train', 'val', 'test', 'experimental'
            )
        ),
    PRIMARY KEY (pattern_id, split_name)
);

-- Compatibility view.
-- Unsplit patterns remain visible.

CREATE VIEW patterns AS
SELECT
    p.pattern_id,
    p.dataset_id,
    p.grid_id,
    p.structure_id,
    p.source_index,
    p.source_file,
    p.spacegroup,
    s.partition
FROM diffraction_patterns p
LEFT JOIN splits s
    ON p.pattern_id = s.pattern_id
    AND s.split_name = 'original_row_split';

-- Reconstruct angle-intensity pairs.

CREATE VIEW pattern_points AS
SELECT
    i.pattern_id,
    i.point_index,
    g.two_theta,
    i.intensity
FROM intensity_points i
JOIN diffraction_patterns p USING (pattern_id)
JOIN grid_points g
    ON p.grid_id = g.grid_id
    AND i.point_index = g.point_index;

-- Metadata for plotting and analysis.

CREATE VIEW pattern_summary AS
SELECT
    p.pattern_id,
    p.dataset_id,
    p.partition,
    p.source_index,
    p.spacegroup,
    d.is_simulated,
    d.radiation,
    d.wavelength_angstrom,
    p.grid_id,
    p.structure_id
FROM patterns p
JOIN datasets d USING (dataset_id);

-- Derived grid lengths, not redundant stored counts.

CREATE VIEW grid_summary AS
SELECT
    g.grid_id,
    g.description,
    COUNT(p.point_index) AS n_points,
    MIN(p.two_theta) AS min_two_theta,
    MAX(p.two_theta) AS max_two_theta
FROM angular_grids g
LEFT JOIN grid_points p USING (grid_id)
GROUP BY g.grid_id, g.description;
