CREATE TABLE datasets (
    dataset_id VARCHAR PRIMARY KEY,
    source_url VARCHAR NOT NULL,
    revision VARCHAR NOT NULL,
    is_simulated BOOLEAN NOT NULL,
    radiation VARCHAR
);

CREATE TABLE patterns (
    pattern_id VARCHAR PRIMARY KEY,
    dataset_id VARCHAR NOT NULL REFERENCES datasets(dataset_id),
    partition VARCHAR NOT NULL,
    source_index INTEGER NOT NULL,
    source_file VARCHAR NOT NULL,
    UNIQUE (dataset_id, partition, source_index)
);

CREATE TABLE pattern_points (
    pattern_id VARCHAR NOT NULL,
    point_index INTEGER NOT NULL,
    two_theta DOUBLE NOT NULL,
    intensity FLOAT NOT NULL
);

CREATE TABLE phases (
    pattern_id VARCHAR REFERENCES patterns(pattern_id),
    phase_index INTEGER NOT NULL,
    spacegroup INTEGER NOT NULL,
    PRIMARY KEY (pattern_id, phase_index)
);

CREATE VIEW pattern_summary AS
SELECT
    p.pattern_id,
    p.dataset_id,
    p.partition,
    p.source_index,
    ph.spacegroup
FROM patterns p
JOIN phases ph USING (pattern_id);
