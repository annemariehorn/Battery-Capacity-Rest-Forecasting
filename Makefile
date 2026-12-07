PY ?= python

.PHONY: all checks table figures baselines models bootstrap ridge-figure trees-figure report-figures slide-figures tuning-figure tune tune-trees test clean andrew-analysis

all: table figures baselines models bootstrap ridge-figure trees-figure report-figures slide-figures andrew-analysis

table:
	$(PY) scripts/build_table.py

figures: table
	$(PY) scripts/make_figures.py

baselines: table
	$(PY) scripts/run_baselines.py

andrew-analysis: table
	$(PY) scripts/run_andrew_analysis.py

models: table
	$(PY) scripts/run_models.py

bootstrap: models
	$(PY) scripts/bootstrap_comparisons.py

ridge-figure: models
	$(PY) scripts/make_ridge_figure.py

trees-figure: models
	$(PY) scripts/make_trees_figure.py

# Figures 1 and 2 of the final report, at print size.
report-figures: models
	$(PY) scripts/make_report_figures.py

# Figures for the final presentation, with text large enough to project.
slide-figures: models
	$(PY) scripts/make_slide_figures.py

tuning-figure: tune-trees
	$(PY) scripts/make_tuning_figure.py

tune: table
	$(PY) scripts/tune_ridge.py

tune-trees: table
	$(PY) scripts/tune_trees.py

# Slower checks behind the results: tuning, robustness, rest-duration sensitivity.
checks: tune tune-trees
	$(PY) scripts/ridge_robustness.py
	$(PY) scripts/rest_duration_sensitivity.py

test:
	$(PY) -m pytest -q

clean:
	rm -rf outputs/figures outputs/results outputs/forecast_examples data/processed/per_cycle_table.csv
