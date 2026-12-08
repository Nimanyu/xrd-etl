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

# Research V2: reproducible grouped CNN experiments.
.PHONY: research

research: data/inputs/.ready
	uv run --locked python -u scripts/audit_leakage.py
	uv run --locked python -u scripts/create_grouped_split.py
	uv run --locked python -u scripts/import_grouped_split.py data/dataset.db
	uv run --locked python -u scripts/prepare_grouped_inputs.py
	uv run --locked python -u -m mseml.check
	uv run --locked python -u scripts/correct_rruff_grid.py
	uv run --locked python -u scripts/train_grouped_original.py
	uv run --locked python -u scripts/train_grouped_moderate.py
	uv run --locked python -u scripts/train_grouped_weighted.py
	uv run --locked python -u scripts/evaluate_grouped.py simpod
	uv run --locked python -u scripts/evaluate_grouped.py rruff
	uv run --locked python -u scripts/positive_control.py
	uv run --locked python -u scripts/train_positive_control_cnn.py
	uv run --locked python -u scripts/bootstrap_metrics.py
	uv run --locked python -u scripts/presentation_figures.py
	@echo "RESEARCH PIPELINE COMPLETE"
