# Space Group Classification of XRD Patterns

Nimanyu Joshi
EMA 5937 — Machine Learning for Materials Science
Model and Report Part II

## Objective

Classify powder X-ray diffraction patterns into five
crystallographic space groups (14, 2, 15, 19, and 4)
and investigate generalization from simulated to
experimental diffraction data.

## Requirements

- Git
- Just
- Podman
- Internet access for initial dataset and dependency downloads

## Reproduce the report

git clone https://github.com/Nimanyu/xrd-etl.git
cd xrd-etl
just

The pipeline automatically downloads and verifies the
datasets, builds DuckDB, generates tensors, trains the
models, evaluates predictions, generates figures, and
compiles the report.

Final report: report/main.pdf

## Datasets

SIMPOD:
https://huggingface.co/datasets/nimanyuj/simpod-five-class

Pinned revision:
9a991c45368d7a49edc2f0c0ae69827d23a03d8c

Experimental RRUFF:
https://github.com/AGI-init/XRDs

Pinned revision:
94ab78472f014a43489c928c692823d7b8d179d5

SIMPOD uses a custom stratified split of the original
Structures_Test.csv file, not the original benchmark split.

| Partition | Dataset | Patterns |
|---|---|---:|
| Training | SIMPOD | 13438 |
| Validation | SIMPOD | 2878 |
| Test | SIMPOD | 2885 |
| Experimental test | RRUFF | 274 |
| Total | | 19475 |

Experimental RRUFF data are not used for model training
or checkpoint selection.

## Database

The final DuckDB database contains four physical tables:

- datasets: source and provenance
- patterns: pattern identifiers and partitions
- pattern_points: diffraction angles and intensities
- phases: crystallographic labels

The database contains 19,475 patterns and 210,160,624
diffraction points.

A temporary array-based staging database is used for
efficient ingestion and is deleted after normalization.

Diffraction points have a logical composite key consisting
of pattern_id and point_index. Key uniqueness and
referential integrity are checked explicitly.

## Preprocessing

Experimental patterns are interpolated onto the nominal
SIMPOD angular grid. Average pooling reduces the final
CNN input to 1,353 intensity values per pattern.

Patterns are normalized by their maximum intensity.

The original dataset partitions are preserved.

## Models and analysis

The default pipeline includes:

- CNN architecture exploration
- Regularized CNN
- Majority-class negative control
- Trained synthetic positive-control MLP
- Simulated and experimental test evaluations
- Confusion matrices and learning curves
- PCA and UMAP visualizations

Earlier MLP and architecture exploration experiments can
be reproduced using just full.

## Repository structure

schema.sql          Final database schema
Makefile            Pipeline dependencies
Justfile            Container execution commands
Containerfile       Reproducible software environment
uv.lock             Locked Python dependencies
src/mseml/          ETL, tensors, models and analysis
scripts/            Dataset and experiment implementations
report/             Typst report source and bibliography

## Validation

Run:

just check

The validation checks database completeness, diffraction
point uniqueness, referential integrity, tensor dimensions,
finite values, class labels and partition separation.

Pattern-level separation does not guarantee independence
between related crystal structures.

## Generated outputs

data/dataset.db
data/inputs/
results/results.json
results/
report/main.pdf

Generated databases, tensors, checkpoints and figures
are not committed to Git.

## Limitations

The models achieve only marginal accuracy improvements
over the majority-class baseline. Experimental
generalization remains limited.

The nominal SIMPOD angular calibration and structural
independence between dataset partitions remain unverified.

See the generated report for a detailed discussion.
