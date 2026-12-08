.PHONY: all check full

all: report/main.pdf

# Download and verify source datasets.
data/source/.ready: scripts/fetch_data.py scripts/simpod.SHA256SUMS
	uv run --locked python -u scripts/fetch_data.py
	touch $@

# Build normalized DuckDB.
data/dataset.db: data/source/.ready schema.sql src/mseml/etl.py src/mseml/etl_staging.py scripts/schema_staging.sql resources/simpod_theta.npy
	uv run --locked python -u -m mseml.etl $@

# Generate database-derived model inputs.
data/inputs/.ready: data/dataset.db src/mseml/tensors.py
	uv run --locked python -u -m mseml.tensors data/dataset.db data/inputs
	touch $@

# Train models, controls and evaluate.
results/.trained: data/inputs/.ready src/mseml/model.py $(wildcard scripts/*.py)
	uv run --locked python -u -m mseml.model
	touch $@

# Consolidate measured results.
results/results.json: results/.trained src/mseml/analysis.py
	uv run --locked python -u -m mseml.analysis

# Generate model comparison figure.
results/model_comparison.png: results/results.json src/mseml/plot.py
	uv run --locked python -u -m mseml.plot

# Generate exploratory visualizations.
results/pca.png results/umap.png &: data/inputs/.ready src/mseml/visualize.py
	uv run --locked python -u -m mseml.visualize

# Compile final report.
report/main.pdf: results/results.json results/model_comparison.png results/pca.png results/umap.png report/main.typ report/refs.bib
	typst compile --root . report/main.typ $@

# Validate database and tensors.
check: data/inputs/.ready
	uv run --locked python -u -m mseml.check

# Supplementary architecture experiments.
full: all
	uv run --locked python -u scripts/train_simpod.py
	uv run --locked python -u scripts/grid_search_simpod.py
	uv run --locked python -u scripts/width_search_simpod.py
	uv run --locked python -u scripts/weighted_width_search.py
	uv run --locked python -u scripts/train_downsample_2.py
	uv run --locked python -u scripts/train_downsample_4.py
	uv run --locked python -u scripts/train_downsample_8.py
	uv run --locked python -u scripts/train_regularized_cnn.py
