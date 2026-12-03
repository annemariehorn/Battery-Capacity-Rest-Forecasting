"""Step 4b: choose boosted-tree settings using only B0005-B0007 (never B0018).

For each setting of (max_depth, n_estimators, learning_rate) and each information
setting: hold out each of B0005-B0007 in turn, train on the other two, and record the
RMSE on the held-out battery (horizons 20-50, pooled over origins, as in the final
scoring). One set of tree settings is chosen for all three information settings, by
the lowest mean validation RMSE across the three held-out batteries and the three
information settings, so the settings differ only in rest inputs (as for ridge).

Speed: a gradient-boosting model trained with N trees contains the models with fewer
trees as its first stages, so each (depth, learning rate) is fitted once with the
largest N and every smaller N is scored with staged_predict. The script first checks
that this gives the same predictions as a separate fit_predict.

Results are saved after every fit, so an interrupted run can be resumed (re-run the
same command). Use --max-seconds to stop cleanly after a time budget.

Usage:  python scripts/tune_trees.py
        python scripts/tune_trees.py --max-seconds 240   # resume in chunks
Output: outputs/results/tune_trees_scores.csv  (one row per setting x fold)
"""
import _setup  # noqa: F401  (lets this script find the project code)

import argparse
import time

import numpy as np
import pandas as pd

from battery_forecast.config import RESULTS_DIR, SETTINGS
from battery_forecast.data import load_cycle_table
from battery_forecast.forecasting import (
    attach_predictions,
    prepare_holdout,
    score_predictions,
)
from battery_forecast.models import fit_predict, make_boosted_trees

VALIDATION_BATTERIES = ["B0005", "B0006", "B0007"]
DEPTHS = [1, 2, 3, 4]
LEARNING_RATES = [0.01, 0.02, 0.05, 0.1]
N_ESTIMATORS = [50, 100, 200, 300, 500, 800]

parser = argparse.ArgumentParser()
parser.add_argument("--max-seconds", type=float, default=None,
                    help="Stop cleanly after this many seconds; re-run to resume.")
args = parser.parse_args()
start = time.time()

table = load_cycle_table()
# Remove B0018 so it can't be used by accident.
table = table[table["battery_id"] != "B0018"]


def rmse_of(split, predictions, setting):
    results = attach_predictions(split["test_examples"], predictions, "boosted_trees", setting)
    return score_predictions(results, by_origin=False)["rmse_mah"].iloc[0]


# --- Check: staged_predict at N trees == a separate fit with N trees -------------
check_split = prepare_holdout(
    table, test_battery="B0007", train_batteries=["B0005", "B0006"],
    setting="future_rest_oracle",
)
full = make_boosted_trees(max_depth=2, learning_rate=0.05, n_estimators=300)
full.fit(check_split["X_train"],
         check_split["y_train"] - check_split["X_train"]["current_capacity_ah"])
stages = list(full.staged_predict(check_split["X_test"]))
for n in (50, 300):
    separate = fit_predict(
        make_boosted_trees(max_depth=2, learning_rate=0.05, n_estimators=n), check_split
    )
    staged = stages[n - 1] + check_split["X_test"]["current_capacity_ah"].to_numpy()
    assert np.allclose(separate, staged), f"staged_predict differs from fit_predict at n={n}"
print("Check passed: staged_predict matches a separate fit_predict.")

# --- Grid search (resumable) -----------------------------------------------------
out_path = RESULTS_DIR / "tune_trees_scores.csv"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()
rows = done.to_dict("records")
finished = {
    (r["max_depth"], r["learning_rate"], r["setting"], r["val_battery"]) for r in rows
}

stopped_early = False
for max_depth in DEPTHS:
    for learning_rate in LEARNING_RATES:
        for setting in SETTINGS:
            for val_battery in VALIDATION_BATTERIES:
                if (max_depth, learning_rate, setting, val_battery) in finished:
                    continue
                if args.max_seconds is not None and time.time() - start > args.max_seconds:
                    stopped_early = True
                    break
                # Train on the other two validation batteries.
                train_batteries = [b for b in VALIDATION_BATTERIES if b != val_battery]
                split = prepare_holdout(
                    table,
                    test_battery=val_battery,
                    train_batteries=train_batteries,
                    setting=setting,
                )
                model = make_boosted_trees(
                    max_depth=max_depth, learning_rate=learning_rate,
                    n_estimators=max(N_ESTIMATORS),
                )
                # Same target as fit_predict: change in capacity from the origin.
                current = split["X_train"]["current_capacity_ah"]
                model.fit(split["X_train"], split["y_train"] - current)
                test_current = split["X_test"]["current_capacity_ah"].to_numpy()
                for n, change in enumerate(model.staged_predict(split["X_test"]), start=1):
                    if n in N_ESTIMATORS:
                        rows.append({
                            "max_depth": max_depth,
                            "learning_rate": learning_rate,
                            "n_estimators": n,
                            "setting": setting,
                            "val_battery": val_battery,
                            "rmse_mah": rmse_of(split, change + test_current, setting),
                        })
                finished.add((max_depth, learning_rate, setting, val_battery))
                pd.DataFrame(rows).to_csv(out_path, index=False)
            if stopped_early:
                break
        if stopped_early:
            break
    if stopped_early:
        break

if stopped_early:
    print(f"Stopped after {args.max_seconds:.0f} s; {len(finished)} of "
          f"{len(DEPTHS) * len(LEARNING_RATES) * len(SETTINGS) * len(VALIDATION_BATTERIES)} "
          "fits done. Re-run the same command to continue.")
    raise SystemExit(0)

# --- Summary ---------------------------------------------------------------------
scores = pd.DataFrame(rows)
keys = ["max_depth", "n_estimators", "learning_rate"]
summary = scores.pivot_table(
    index=keys + ["setting"], columns="val_battery", values="rmse_mah"
)
summary["mean"] = summary.mean(axis=1)

# One set of tree settings for all three information settings.
overall = summary["mean"].groupby(keys).mean().rename("mean_rmse_mah")
pd.set_option("display.max_rows", None)
pd.set_option("display.width", 140)
print("\nTen lowest mean validation RMSE (mAh) across the three held-out batteries")
print("and the three information settings:")
print(overall.sort_values().head(10).round(1))

best = overall.idxmin()
print(f"\nChosen: max_depth={best[0]}, n_estimators={best[1]}, learning_rate={best[2]}")
print("\nChosen settings, by information setting (mean over held-out batteries):")
print(summary.loc[best].round(1))

print("\nBest mean RMSE for each max_depth (shows how sensitive the choice is):")
print(overall.groupby(level="max_depth").min().round(1))
print("\nBest mean RMSE for each learning_rate:")
print(overall.groupby(level="learning_rate").min().round(1))
print("\nBest mean RMSE for each n_estimators:")
print(overall.groupby(level="n_estimators").min().round(1))
print("\nCurrent defaults (depth 2, 300 trees, 0.05) for reference:")
print(round(overall.loc[(2, 300, 0.05)], 1))
