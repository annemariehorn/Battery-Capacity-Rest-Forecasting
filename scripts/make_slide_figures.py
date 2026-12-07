"""Slide figures, with text large enough to project: report Figure 1, one panel per slide.
Also draws the baseline, ridge and boosted-tree forecasts at slide size.

Usage:  python scripts/run_baselines.py and scripts/run_models.py   (create the predictions first)
        python scripts/make_slide_figures.py
Output: outputs/figures/slide_capacity_history.png (slide 2),
        outputs/figures/slide_rest_vs_change.png (slide 3),
        outputs/figures/slide_ridge_comparison.png (slide 6),
        outputs/figures/slide_boosted_trees_comparison.png (slide 8),
        outputs/figures/slide_baselines.png (slide 5)
"""
import _setup  # noqa: F401

from battery_forecast.config import FIGURE_DIR
from battery_forecast.data import load_cycle_table
from battery_forecast.plotting import plot_data_panel

table = load_cycle_table()
for name, panel, size in [("slide_capacity_history.png", "capacity", (9, 6)),
                          ("slide_rest_vs_change.png", "rest", (10, 6))]:
    out = FIGURE_DIR / name
    plot_data_panel(table, out, panel, figsize=size)
    print(f"Saved {out}")

# Ridge and tree forecast comparisons, sized for the slide layout (1180 x 400 px).
import pandas as pd  # noqa: E402

from battery_forecast.config import RESULTS_DIR, TEST_BATTERY  # noqa: E402
from battery_forecast.plotting import plot_baselines_slide, plot_rest_comparison  # noqa: E402

path = RESULTS_DIR / "model_predictions.csv"
if not path.exists():
    raise SystemExit(f"{path} not found. Run `python scripts/run_models.py` first.")
predictions = pd.read_csv(path)
for model in ("ridge", "boosted_trees"):
    out = FIGURE_DIR / f"slide_{model}_comparison.png"
    plot_rest_comparison(table, predictions, TEST_BATTERY, out, model=model,
                         fontsize=14, figsize=(11.8, 4.0), title=False, dpi=200)
    print(f"Saved {out}")

# Baseline forecasts (slide 5), same style, sized for the slide layout (1664 x 444 px).
path = RESULTS_DIR / "baseline_predictions.csv"
if not path.exists():
    raise SystemExit(f"{path} not found. Run `python scripts/run_baselines.py` first.")
out = FIGURE_DIR / "slide_baselines.png"
plot_baselines_slide(table, pd.read_csv(path), TEST_BATTERY, out)
print(f"Saved {out}")
