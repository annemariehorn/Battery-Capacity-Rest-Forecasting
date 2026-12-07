# Baselines, post-rest recovery, and end-of-life forecasts

## Baselines

We compared three simple forecasts on B0018 using predictions made at discharges 30, 45, and 60. We scored each forecast 20–50 discharges ahead and pooled the errors across the three starting points. Holding capacity constant at its last measured value gave a root-mean-square error (RMSE) of 154.5 mAh. Fitting a linear trend to the last 20 measurements reduced RMSE to 94.9 mAh. An exponential trend over the same window gave the lowest error of the three baselines, 87.4 mAh.

We also checked how much the fitting window mattered. Using the last 10 measurements gave linear and exponential RMSEs of 66.5 and 64.7 mAh. Using the last 30 gave 108.5 and 102.9 mAh. We kept the original 20-measurement window for the main comparison because we evaluated these alternatives on B0018, the test battery.

## How long did capacity stay elevated after a rest?

We counted a rest as long when its estimated duration exceeded the 90th percentile for that battery, matching the markers in the capacity-history figure. For each qualifying rest, we used the last capacity measured before the rest as a reference. Starting at the first discharge after the rest, we counted consecutive measurements above that reference. If the first measurement showed no increase, the duration was zero.

Sometimes another long rest occurred, or the battery record ended, while capacity was still above the reference. In those cases we knew the minimum duration. To show how this affected the median, we calculated it twice, first assigning each interrupted event its shortest possible duration and then allowing each to last indefinitely. The resulting range reflects incomplete follow-up.

| Battery | Long rests | Immediate increases | Median initial change (mAh) | Events with incomplete follow-up | Median duration (discharges) |
|---|---:|---:|---:|---:|---:|
| B0005 | 17 | 14 | 10.7 | 6 | 1–5 |
| B0006 | 17 | 15 | 26.5 | 6 | 2–5 |
| B0007 | 17 | 14 | 10.0 | 6 | 1–3 |
| B0018 | 13 | 12 | 41.7 | 1 | 4 |

On B0018, capacity increased immediately after 12 of 13 long rests. Across all 13 events, the median initial increase was 41.7 mAh, and capacity stayed above the pre-rest reading for a median of four discharges. The percentile cutoffs were about 1.5–1.6 hours across the four batteries. Repeating the analysis with a stricter cutoff of more than 10 hours selected nine events on B0018. All nine showed an immediate increase. The median increase rose to 62.0 mAh, while the median duration remained four discharges.

These durations describe measured capacity relative to the last pre-rest reading. Some intervening impedance tests had no recorded duration, so estimated rest times are upper bounds. B0005, B0006, and B0007 also shared a testing schedule. Determining whether a particular rest schedule extends battery life would require a study that deliberately varies the timing of rests.

**Figure caption.** Consecutive discharges above the last pre-rest capacity after rests exceeding each battery’s 90th percentile. Each point represents one rest. A circle marks an observed return to or below the pre-rest capacity. A triangle marks the minimum duration for an event whose follow-up ended while capacity was still elevated.

## When did B0018 reach the end-of-life threshold?

We defined end of life as the first measured discharge capacity strictly below 1.5 Ah. B0018 reached that threshold at discharge 70. We used observations through discharges 30, 45, and 60 to predict when the crossing would occur. At those three starting points, the battery had 40, 25, and 10 discharges remaining before the observed crossing.

For this analysis, we refitted ridge regression and boosted trees on B0005–B0007 using forecast targets up to 100 discharges ahead. We retained the model settings selected for the main capacity analysis. Each forecast stopped after 100 discharges or at the end of B0018’s record, whichever came first. This gave 100, 87, and 72 forecast steps from the three starting points. The future-rest setting uses rest times recorded after the forecast was made.

Each table entry is the predicted discharge number at the first crossing. A dash means that the forecast stayed at or above 1.5 Ah throughout the available window.

| Method and inputs | From discharge 30 | From discharge 45 | From discharge 60 |
|---|---:|---:|---:|
| Persistence | — | — | — |
| Linear trend | 65 | 62 | 115 |
| Exponential trend | 68 | 63 | 118 |
| Ridge, capacity only | 78 | 71 | 83 |
| Ridge, past rest | 79 | 69 | 81 |
| Ridge, future rest | 78 | 73 | 69 |
| Boosted trees, capacity only | 72 | 62 | 80 |
| Boosted trees, past rest | 72 | 61 | 77 |
| Boosted trees, future rest | 81 | 74 | 83 |

At discharge 60, only ten discharges remained before the crossing. Capacity-only ridge predicted discharge 83, which was 13 discharges late. Supplying actual future rest times moved the prediction to discharge 69, one discharge early. The benefit depended on when the forecast was made. From discharge 30, both ridge versions predicted 78. From discharge 45, adding future rest moved the estimate from one discharge late to three late. For boosted trees, supplying future rest moved the estimate farther from the crossing at two of the three starting points.

The timing results show why it is worth evaluating the crossing directly. A model can reduce its average capacity error and still miss the discharge at which a replacement threshold is reached. All three forecasts refer to one crossing on one battery, and actual future rests would need to be known in advance to use the future-rest model in practice.

## Reproducing the analysis

From the repository root, run:

    python scripts/build_table.py
    python scripts/run_baselines.py
    python scripts/run_andrew_analysis.py

The baseline script prints the pooled and per-origin scores. The secondary analysis writes its tables to `outputs/results/` and the recovery figure to `outputs/figures/post_rest_duration.png`.

| Output in `outputs/results/` | Contents |
|---|---|
| `post_rest_events.csv` | One row per qualifying rest event and cutoff rule |
| `post_rest_summary.csv` | Gains and duration bounds by battery and cutoff rule |
| `trend_window_check.csv` | Linear and exponential baseline scores for 10-, 20-, and 30-measurement windows |
| `eol_predictions.csv` | Predicted and observed capacities at each forecast step |
| `eol_crossings.csv` | Observed crossing, predicted crossing, and timing error for each method and origin |
