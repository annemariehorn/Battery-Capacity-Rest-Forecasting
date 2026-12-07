"""Run Andrew's secondary analyses after scripts/build_table.py."""
import _setup  # noqa: F401

import matplotlib.pyplot as plt
import pandas as pd

from battery_forecast.baselines import run_all_baselines
from battery_forecast.config import (EOL_MAX_HORIZON, EOL_THRESHOLD_AH, FIGURE_DIR,
                                     RESULTS_DIR, SETTINGS, TEST_BATTERY)
from battery_forecast.data import load_cycle_table
from battery_forecast.forecasting import attach_predictions, prepare_holdout, score_predictions
from battery_forecast.models import fit_predict, make_boosted_trees, make_ridge


def post_rest(table):
    events = []
    for battery, group in table.groupby("battery_id"):
        g = group.sort_values("discharge_cycle").reset_index(drop=True)
        rest = g.rest_time_upper_bound_h
        for rule, cutoff in [("top_decile", rest.quantile(.9)), ("over_10h", 10)]:
            starts = list(g.index[rest > cutoff])
            for i, start in enumerate(starts):
                stop = starts[i + 1] if i + 1 < len(starts) else len(g)
                gain = 1000 * (g.capacity_ah.iloc[start:stop] - g.capacity_ah.iloc[start - 1])
                returns = gain.index[gain <= 0]
                # Offset 0 is the first discharge after rest. A missed return is censored.
                returned = len(returns) > 0
                duration = int(returns[0] - start) if returned else None
                events.append(dict(battery=battery, rule=rule, cutoff_h=cutoff,
                                   cycle=g.discharge_cycle.iloc[start], rest_h=rest.iloc[start],
                                   initial_gain_mah=gain.iloc[0], return_offset=duration,
                                   last_observed_offset=len(gain)-1, censored=not returned))
    events = pd.DataFrame(events)
    events.to_csv(RESULTS_DIR / "post_rest_events.csv", index=False)
    summaries = []
    for (battery, rule), g in events.groupby(["battery", "rule"]):
        # Bounds on median duration. A censored return occurs after last observed offset.
        lower = g.return_offset.fillna(g.last_observed_offset + 1)
        upper = g.return_offset.fillna(float("inf"))
        summaries.append(dict(battery=battery, rule=rule, events=len(g),
                              positive=int((g.initial_gain_mah > 0).sum()),
                              median_gain_mah=g.initial_gain_mah.median(),
                              censored=int(g.censored.sum()), median_lower=lower.median(),
                              median_upper=upper.median()))
    summary = pd.DataFrame(summaries)
    summary.to_csv(RESULTS_DIR / "post_rest_summary.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharey=True, layout="constrained")
    for ax, (battery, g) in zip(axes.flat, events[events.rule == "top_decile"].groupby("battery")):
        seen = g[~g.censored]
        cens = g[g.censored]
        ax.scatter(seen.cycle, seen.return_offset, label="Observed return")
        ax.scatter(cens.cycle, cens.last_observed_offset + 1, marker="^", color="darkorange",
                   label="Minimum duration")
        ax.set_title(battery)
        ax.set_xlabel("First discharge after long rest")
        ax.set_ylabel("Discharges above pre-rest capacity")
    axes.flat[0].legend(fontsize=8)
    fig.savefig(FIGURE_DIR / "post_rest_duration.png", dpi=180)
    plt.close(fig)


def end_of_life(table):
    frames = []
    for setting in SETTINGS:
        split = prepare_holdout(table, setting=setting, max_horizon=EOL_MAX_HORIZON)
        test = split["test_examples"]
        if setting == "capacity_only":
            for name, p in run_all_baselines(table, test).items():
                frames.append(attach_predictions(test, p, name, setting))
            windows = []
            for window in [10, 20, 30]:
                for name, p in run_all_baselines(table, test, window).items():
                    if name != "persistence":
                        scores = score_predictions(attach_predictions(test, p, name, setting),
                                                   by_origin=False)
                        windows.append(scores.assign(window=window))
            pd.concat(windows).to_csv(RESULTS_DIR / "trend_window_check.csv", index=False)
        for name, factory in [("ridge", make_ridge), ("boosted_trees", make_boosted_trees)]:
            frames.append(attach_predictions(test, fit_predict(factory(), split), name, setting))
    predictions = pd.concat(frames, ignore_index=True)
    predictions.to_csv(RESULTS_DIR / "eol_predictions.csv", index=False)
    battery = table[table.battery_id == TEST_BATTERY]
    observed = int(battery.loc[battery.capacity_ah < EOL_THRESHOLD_AH, "discharge_cycle"].min())
    records = []
    for (name, setting, origin), g in predictions.groupby(["model", "setting", "origin_cycle"]):
        crossing = g.loc[g.predicted_capacity_ah < EOL_THRESHOLD_AH, "target_cycle"].min()
        records.append(dict(model=name, setting=setting, origin=origin, last_cycle=g.target_cycle.max(),
                            observed_cycle=observed, predicted_cycle=crossing,
                            error_cycles=crossing-observed, crossed=pd.notna(crossing)))
    pd.DataFrame(records).to_csv(RESULTS_DIR / "eol_crossings.csv", index=False)


if __name__ == "__main__":
    RESULTS_DIR.mkdir(exist_ok=True, parents=True)
    FIGURE_DIR.mkdir(exist_ok=True, parents=True)
    table = load_cycle_table()
    post_rest(table)
    end_of_life(table)
