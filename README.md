# Forecasting Battery Capacity Fade and End of Life: The Role of Rest Periods

CEE 580 (Data Science and Machine Learning for Engineers), Duke University, Fall 2026
**Lithium Learners:** Andrew Geyser, Annemarie Horn, Emi Sohi

## The project in plain language

A lithium-ion battery holds less charge each time it is used. NASA repeatedly charged and
fully discharged four commercial battery cells (labeled **B0005, B0006, B0007 and B0018**)
until they wore out. Each full discharge is one **discharge measurement** (one cycle) and
records the cell's **capacity**: how much charge it delivered, in ampere-hours (Ah).
New cells hold about 2.0 Ah.

Capacity mostly declines, but after the cells sat unused for a while (a **rest**), capacity
temporarily jumps back up. Most forecasting models ignore this.

![Capacity history of the four cells and capacity change after rests](docs/figures/capacity-and-rest.png)

*(a) Capacity of each cell; triangles mark measurements after a rest longer than 10 hours,
and the dashed line is the 1.5 Ah end-of-life threshold. (b) Change in capacity against the
rest before it (axis linear below 1 hour, logarithmic above). Figure 1 of the final report.*

**Question.** When forecasting a battery's capacity 20–50 measurements ahead, does giving
the model information about rest periods make the forecast more accurate on a battery the
model has never seen?

**Hypothesis.** Supplying the actual future rest times (an *oracle* setting, as if the test
schedule were known in advance) reduces root-mean-square error (RMSE) 20–50 measurements
ahead by at least 10% for both ridge regression and boosted trees. The competing
explanation: with only three training batteries, or because recent capacity already
reflects past rests, the rest information adds nothing.

**Answer (final report).** Using capacity history alone, ridge regression and boosted trees
forecast held-out battery B0018 with less than half the error of trend baselines. Future
rest cut ridge error by a further 15–28%, depending on how long the unrecorded impedance
tests are assumed to take, but the cautious bootstrap interval includes zero, and tuned
trees gained only 7.6%. The hypothesis is not supported as stated: rest information shows
potential but unestablished predictive value, and it is not ready for practical use.

## How the forecasting works

```
measurements 1 ... 30 | 31 ........................ 80
  model sees these    |  model predicts these (horizons 1-50)
                      ^ forecast origin = 30
```

- Forecasts are made at origins 30, 45 and 60 on the **held-out battery B0018**, the only
  battery tested on its own schedule. Models train on B0005–B0007.
- Ridge regression and boosted trees are each run in three **information settings**:
  `capacity_only`, `past_rest` (rest times up to the origin) and
  `future_rest_oracle` (plus the actual future rest times).
- The primary score is RMSE in mAh over horizons 20–50 (31 predictions per origin).
- Measurements are never split randomly: neighboring measurements are nearly identical,
  so a random split would leak the answer.

## Repository layout

```
data/
  raw/                  the four NASA .mat files (do not edit) + source and checksums
  processed/            per_cycle_table.csv (generated)
src/battery_forecast/
  config.py             shared settings: batteries, origins, horizons, thresholds
  data.py               build/load the per-discharge table, rest-time estimates
  forecasting.py        forecast examples, hold-out splits, scoring
  baselines.py          persistence, linear trend, exponential trend
  models.py             ridge regression and boosted trees (both tuned on B0005-B0007)
  uncertainty.py        paired block bootstraps for comparing settings
  plotting.py           figures for exploration, the report and the slides
scripts/                runnable steps (see below)
tests/                  pytest checks, including no-leakage tests
docs/                   proposal, feedback, decisions log, results notes, README figures
notebooks/              scratch exploration (not part of the pipeline)
outputs/                figures and results (generated, not committed)
```

## Setup

Python 3.9 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running everything

```bash
python scripts/build_table.py              # 1. per-discharge table  -> data/processed/
python scripts/make_figures.py             # 2. exploratory figures  -> outputs/figures/
python scripts/run_baselines.py            # 3. baselines on B0018   -> outputs/results/
python scripts/run_andrew_analysis.py      # 3b. post-rest recovery, trend windows, and end-of-life forecasts
python scripts/tune_ridge.py               # 4. choose ridge settings on B0005-B0007 (slow, ~1-2 min)
python scripts/tune_trees.py               # 4b. choose tree settings on B0005-B0007 (slow, ~15-20 min; resumable)
python scripts/run_models.py               # 5. ridge + boosted trees (both tuned) on B0018
python scripts/run_models.py --all-holdouts  #   + robustness: hold out each battery
python scripts/bootstrap_comparisons.py    # 6. 95% intervals: does rest information help?
python scripts/make_ridge_figure.py        # 7. ridge forecasts with/without future rest
python scripts/make_trees_figure.py        # 7b. tree forecasts with/without future rest
python scripts/make_tuning_figure.py       # 7c. tree tuning figure (needs step 4b's scores)
python scripts/make_report_figures.py      # 7d. Figures 1-2 of the final report, at print size
python scripts/make_slide_figures.py       # 7e. figures for the final presentation
python scripts/ridge_robustness.py         # 8. robustness: other batteries, origins, horizons (~2 min)
python scripts/rest_duration_sensitivity.py  # 9. assumed impedance-test length 0/15/32 min
python -m pytest                           # tests
```

With `make`, run `make all` to rebuild the data table, main forecasts, figures
(including the final report's and the slides'), post-rest analysis, and end-of-life results.
Run `make checks` for the slower tuning and sensitivity analyses, and `make test`
for the test suite.

## Results (as in the final report)

RMSE (mAh) on B0018, horizons 20–50, pooled over origins 30, 45 and 60.

| Method | Capacity only | + past rest | + future rest (oracle) |
|---|---|---|---|
| Persistence | 154.5 | | |
| Linear trend (last 20 measurements) | 94.9 | | |
| Exponential trend (last 20 measurements) | 87.4 | | |
| Ridge, raw rest hours (initial specification) | 35.5 | 35.5 | 36.7 |
| **Ridge, log rest hours (refinement)** | **34.7** | 33.5 | **25.1** |
| Boosted trees, untuned (initial: depth 2, 300 trees, rate 0.05) | 44.4 | 43.7 | 31.6 |
| **Boosted trees, tuned (depth 1, 200 trees, rate 0.1)** | **36.6** | 39.5 | **33.8** |

![Ridge and boosted-tree forecasts for B0018 with and without future rest](docs/figures/forecasts-with-and-without-rest.png)

*Ridge regression (top) and boosted-tree (bottom) forecasts for B0018 from measurements 30,
45 and 60, using capacity history only (blue, dashed) or also the actual future rest times
(orange). Gray bands: scored horizons; RMSE of each forecast at top right. Future rest helps
ridge mainly from measurement 60 and the trees only from 45. Figure 2 of the final report.*

Improvement for ridge with log rest hours, with two approximate 95% bootstrap sensitivity intervals
(`scripts/bootstrap_comparisons.py`, block length 10):

| Comparison | Reduction | Within-origin interval | Target-block interval* |
|---|---|---|---|
| Past rest vs capacity only | 3.7% | −0.4 to 9.5% | −4.6 to 8.7% |
| Future rest vs capacity only | 27.9% | 10.8 to 49.6% | −1.7 to 52.5% |
| Future rest vs past rest | 25.1% | 10.7 to 44.2% | 2.7 to 48.4% |

\*Keeps forecasts of the same measurement from overlapping origins together. It accounts for
more of the dependence than the within-origin version and is wider here, but it is not
guaranteed to be conservative. Its lower end moves between about −6% and +6% with block length
(5–15). The comparison is favored in about 97% of resamples, which is not the probability that
the improvement is real; its size is uncertain with one independent test battery.

Improvement for tuned boosted trees, same intervals (block length 10):

| Comparison | Reduction | Within-origin interval | Target-block interval* |
|---|---|---|---|
| Past rest vs capacity only | −7.9% (worse) | −20.1 to −3.1% | −22.5 to −0.1% |
| Future rest vs capacity only | 7.6% | −37.9 to 36.5% | −33.7 to 29.6% |
| Future rest vs past rest | 14.4% | −15.8 to 38.1% | −11.5 to 31.1% |

Tuning lowered the capacity-only trees from 44.4 to 36.6 mAh but left the future-rest trees
near where they were (31.6 untuned, 33.8 tuned), so the apparent 28.8% gain from future rest
in the untuned trees shrinks to 7.6%, below the 10% hypothesis threshold, with intervals
that include zero. The target-block interval ends move by up to about 7 percentage points
with block length (5-15).

Rest-duration sensitivity (`scripts/rest_duration_sensitivity.py`): rest times are upper
bounds because impedance-test durations were not recorded. The primary result uses those
original estimates (0 minutes). As scenarios, each test is assumed to last 15 or 32 minutes,
capped at its own timestamp window (time until the next operation; typically 32 minutes,
minimum 14.7). Future rest then improves ridge by 27.9% / 23.2% / 15.4% over capacity only
(and 25.1% / 18.6% / 8.8% over past rest) for 0 / 15 / 32 minutes. The point estimates stay
positive but shrink, and the intervals widen: the result is sensitive to how rest is measured.
The robustness checks below use the original rest estimates.

Robustness (`scripts/ridge_robustness.py`): future rest also lowers ridge RMSE with each of
B0005–B0007 as the test battery (8–19%), by more than 5% at 9 of 13 origins from 20 to 80
on B0018 (worse by more than 5% only at origin 65; within 5% at origins 45, 70 and 80), and
for every horizon window (28–56%).

Ridge settings were chosen on B0005–B0007 only (`docs/decisions.md`). B0018 was scored
first with raw rest hours and then with log rest hours; both are reported. Boosted-tree
settings were chosen the same way (`scripts/tune_trees.py`, `docs/decisions.md`) and B0018
was then scored once with them; the untuned first result is kept in the table for comparison.

### Post-rest recovery and end-of-life forecasts

After rests longer than 10 hours (the rule used in the final report), B0018's
capacity rose every time (9 of 9; median increase 62.0 mAh) and stayed above its
last pre-rest reading for a median of four discharges. The training batteries were
similar (median increases 27–49 mAh, lasting about 4–5 discharges). Using each
battery's longest 10% of rests instead gave 12 increases in 13 events on B0018
(median 41.7 mAh) and the same four-discharge median.

B0018 first fell below 1.5 Ah at discharge 70. Using measurements through
discharge 60, capacity-only ridge predicted the crossing at discharge 83.
Supplying the actual future rest times moved the prediction to discharge 69.
The benefit varied by model and forecast origin, and with three origins and a
single crossing on one battery these results are illustrative.

See [Andrew’s results](docs/andrew-results.md) for the baseline comparison,
recovery figure caption, full crossing table, and reproduction commands.

## Key dates

| Deliverable | Due |
|---|---|
| Progress report | Mon Nov 16, 11:59 PM |
| Final report | Wed Dec 9, 11:59 PM |
| Final-presentation slides | Thu Dec 10, 11:59 PM |
| Final presentation | Fri Dec 11, 9:00 AM–12:00 PM |

## Data source

Saha, B., & Goebel, K. (2007). *Battery data set*. NASA Prognostics Data Repository,
NASA Ames Research Center. Details and checksums: [`data/raw/README.md`](data/raw/README.md).
