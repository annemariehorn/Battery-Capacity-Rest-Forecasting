"""Slide figures, with text large enough to project: report Figure 1, one panel per slide.
Also draws the ridge and boosted-tree forecast comparisons at slide size.

Usage:  python scripts/run_models.py          (creates the predictions first)
        python scripts/make_slide_figures.py
Output: outputs/figures/slide_capacity_history.png (slide 2),
        outputs/figures/slide_rest_vs_change.png (slide 3),
        outputs/figures/slide_ridge_comparison.png (slide 6),
        outputs/figures/slide_boosted_trees_comparison.png (slide 8)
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
from battery_forecast.plotting import plot_rest_comparison  # noqa: E402

path = RESULTS_DIR / "model_predictions.csv"
if not path.exists():
    raise SystemExit(f"{path} not found. Run `python scripts/run_models.py` first.")
predictions = pd.read_csv(path)
for model in ("ridge", "boosted_trees"):
    out = FIGURE_DIR / f"slide_{model}_comparison.png"
    plot_rest_comparison(table, predictions, TEST_BATTERY, out, model=model,
                         fontsize=14, figsize=(11.8, 4.0), title=False, dpi=200)
    print(f"Saved {out}")
