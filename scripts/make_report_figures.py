"""Final-report figures, drawn at the size they are printed (6.5 in wide) so text stays readable.

Figure 1 combines the capacity history and the capacity change after rests;
Figure 2 is the ridge forecast comparison (saved as report_fig3_ridge.png, its number in
an earlier draft). Slide versions of Figure 1 come from make_slide_figures.py.

Usage:  python scripts/run_models.py          (creates the predictions first)
        python scripts/make_report_figures.py
Output: outputs/figures/report_fig1_data.png, outputs/figures/report_fig3_ridge.png
"""
import _setup  # noqa: F401

import pandas as pd

from battery_forecast.config import FIGURE_DIR, RESULTS_DIR, TEST_BATTERY
from battery_forecast.data import load_cycle_table
from battery_forecast.plotting import plot_data_overview, plot_rest_comparison

table = load_cycle_table()
out1 = FIGURE_DIR / "report_fig1_data.png"
plot_data_overview(table, out1)
print(f"Saved {out1}")

path = RESULTS_DIR / "model_predictions.csv"
if not path.exists():
    raise SystemExit(f"{path} not found. Run `python scripts/run_models.py` first.")
out3 = FIGURE_DIR / "report_fig3_ridge.png"
plot_rest_comparison(table, pd.read_csv(path), TEST_BATTERY, out3, model="ridge",
                     fontsize=8, figsize=(6.5, 2.5), title=False, dpi=300)
print(f"Saved {out3}")
