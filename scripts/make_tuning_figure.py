"""Boosted-tree tuning figure: validation error for every setting tried.

Shows the mean RMSE on the held-out batteries B0005-B0007 (averaged over the three
held-out batteries and the three information settings, the quantity scripts/tune_trees.py
minimises) against the number of trees, one line per learning rate, one panel per tree
depth. B0018 is not used. The figure shows how flat the best region is.

Usage:  python scripts/tune_trees.py        (creates the scores first; slow)
        python scripts/make_tuning_figure.py
Output: outputs/figures/tree_tuning_validation.png
"""
import _setup  # noqa: F401

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from battery_forecast.config import FIGURE_DIR, RESULTS_DIR  # noqa: E402
from battery_forecast.models import make_boosted_trees  # noqa: E402

path = RESULTS_DIR / "tune_trees_scores.csv"
if not path.exists():
    raise SystemExit(f"{path} not found. Run `python scripts/tune_trees.py` first.")

scores = pd.read_csv(path)
keys = ["max_depth", "learning_rate", "n_estimators"]
overall = scores.groupby(keys)["rmse_mah"].mean().rename("rmse").reset_index()
best = overall.loc[overall["rmse"].idxmin()]

# The untuned starting point (depth 2, 300 trees, rate 0.05) for reference.
untuned = overall[(overall["max_depth"] == 2) & (overall["learning_rate"] == 0.05)
                  & (overall["n_estimators"] == 300)]["rmse"].iloc[0]

depths = sorted(overall["max_depth"].unique())
rates = sorted(overall["learning_rate"].unique())
n_values = sorted(overall["n_estimators"].unique())
colors = dict(zip(rates, ["#bdd7e7", "#6baed6", "#3182bd", "#08519c"]))
ink, muted = "#191919", "#666666"
ymax = 66  # the slowest settings go above this; cut off so the best region is readable

fig, axes = plt.subplots(1, len(depths), figsize=(3.6 * len(depths), 4.4),
                         sharey=True, constrained_layout=True)
for ax, depth in zip(axes, depths):
    for rate in rates:
        g = overall[(overall["max_depth"] == depth) & (overall["learning_rate"] == rate)]
        g = g.sort_values("n_estimators")
        x = [n_values.index(n) for n in g["n_estimators"]]
        ax.plot(x, g["rmse"], marker="o", markersize=4, linewidth=1.8,
                color=colors[rate], label=f"learning rate {rate:g}")
    ax.axhline(untuned, color="#999999", linestyle=":", linewidth=1.2)
    if depth == best["max_depth"]:
        ax.scatter([n_values.index(best["n_estimators"])], [best["rmse"]], s=170,
                   facecolors="none", edgecolors="#f47230", linewidths=2.2, zorder=5,
                   label="chosen setting")
    ax.set_title(f"max depth {depth}", fontsize=12, color=ink)
    ax.set_xticks(range(len(n_values)), [str(n) for n in n_values])
    ax.set_xlabel("Number of trees", fontsize=11, color=ink)
    ax.set_ylim(53, ymax)
    ax.tick_params(labelsize=10, colors=muted)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

axes[0].set_ylabel("Mean validation RMSE (mAh)\n(held-out B0005-B0007, 3 settings)",
                   fontsize=11, color=ink)
axes[-1].text(0.98, untuned + 0.3, f"untuned start: {untuned:.1f}", transform=axes[-1].get_yaxis_transform(),
              ha="right", va="bottom", fontsize=9, color=muted)
# One legend entry per label, collected from all panels (the chosen-setting marker
# is only drawn in the panel with the best depth).
entries = {}
for ax in axes:
    for h, l in zip(*ax.get_legend_handles_labels()):
        entries.setdefault(l, h)
handles, labels = list(entries.values()), list(entries.keys())
fig.legend(handles, labels, loc="outside lower center", ncol=5,
           frameon=False, fontsize=10)
fig.suptitle(
    f"Boosted-tree tuning on B0005-B0007: best {best['rmse']:.1f} mAh "
    f"(depth {int(best['max_depth'])}, {int(best['n_estimators'])} trees, "
    f"rate {best['learning_rate']:g}). Values above {ymax} mAh cut off.",
    fontsize=12, color=ink)

out = FIGURE_DIR / "tree_tuning_validation.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=200)
plt.close(fig)

# The figure should show the same choice that run_models.py uses as its default.
defaults = make_boosted_trees().get_params()
assert (defaults["max_depth"], defaults["n_estimators"], defaults["learning_rate"]) == (
    best["max_depth"], best["n_estimators"], best["learning_rate"]
), "make_boosted_trees defaults differ from the best setting in the tuning scores."
print(f"Saved {out}")
