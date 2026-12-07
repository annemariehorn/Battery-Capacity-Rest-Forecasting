"""Figures used in the reports."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import BATTERIES, EOL_THRESHOLD_AH  # noqa: E402

# Readable names for figure legends (code names use underscores).
DISPLAY_NAMES = {
    "persistence": "Persistence",
    "linear_trend": "Linear trend",
    "exponential_trend": "Exponential trend",
    "ridge": "Ridge regression",
    "ridge_raw_rest": "Ridge (raw rest hours)",
    "boosted_trees": "Boosted trees",
    "capacity_only": "capacity only",
    "past_rest": "past rest",
    "future_rest_oracle": "future rest, oracle",
}


def _label(name):
    return DISPLAY_NAMES.get(name, name.replace("_", " "))


def plot_capacity_history(table, path, long_rest_quantile=0.90):
    """Figure 1: capacity vs discharge measurement, long rests marked."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    for ax, battery in zip(axes.flat, BATTERIES):
        group = table[table["battery_id"] == battery]
        cutoff = group["rest_time_upper_bound_h"].quantile(long_rest_quantile)
        long_rests = group[group["rest_time_upper_bound_h"] > cutoff]

        ax.plot(group["discharge_cycle"], group["capacity_ah"], label="Measured capacity")
        ax.scatter(
            long_rests["discharge_cycle"], long_rests["capacity_ah"],
            color="darkorange", label="Longest 10% of rest estimates", zorder=3,
        )
        ax.axhline(EOL_THRESHOLD_AH, color="crimson", linestyle="--",
                   label=f"Study threshold: {EOL_THRESHOLD_AH} Ah")
        ax.set(title=battery, xlabel="Discharge measurement number", ylabel="Capacity (Ah)")
        ax.legend(fontsize=8)

    fig.suptitle("Battery capacity over time")
    _save(fig, path)


def plot_rest_vs_capacity_change(table, path, fontsize=12):
    """Figure 2: change in capacity vs preceding rest estimate."""
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)

    for battery in BATTERIES:
        group = table[table["battery_id"] == battery].dropna(
            subset=["rest_time_upper_bound_h", "capacity_change_mah"]
        )
        ax.scatter(group["rest_time_upper_bound_h"], group["capacity_change_mah"],
                   label=battery, alpha=0.65, s=25)

    ax.set_xscale("symlog", linthresh=1)  # linear near zero, logarithmic beyond 1 h
    ax.axhline(0, color="gray", linewidth=1)
    ax.set_title("Are longer rest estimates followed by capacity increases?", fontsize=fontsize + 1)
    ax.set_xlabel("Rest-time upper bound (hours; symmetric log scale)", fontsize=fontsize)
    ax.set_ylabel("Change from previous capacity measurement (mAh)", fontsize=fontsize)
    ax.tick_params(labelsize=fontsize - 1)
    ax.legend(title="Battery", fontsize=fontsize - 1)
    _save(fig, path)


REPORT_COLORS = {"B0005": "#4C78A8", "B0006": "#72B7B2", "B0007": "#9D7BB8", "B0018": "#E4572E"}


def _capacity_panel(ax, table, long_rest_h, fontsize, marker_size=12, line_width=1.1):
    """Capacity of every battery, long rests marked with triangles, 1.5 Ah line."""
    for battery in BATTERIES:
        g = table[table["battery_id"] == battery]
        ax.plot(g["discharge_cycle"], g["capacity_ah"], color=REPORT_COLORS.get(battery),
                linewidth=line_width, label=battery + (" (test)" if battery == "B0018" else ""))
        long = g[g["rest_time_upper_bound_h"] > long_rest_h]
        ax.scatter(long["discharge_cycle"], long["capacity_ah"], marker="^", s=marker_size,
                   color="#191919", zorder=3,
                   label=f"After a rest > {long_rest_h} h" if battery == BATTERIES[-1] else None)
    ax.axhline(EOL_THRESHOLD_AH, color="#666666", linestyle="--", linewidth=0.9)
    ax.text(2, EOL_THRESHOLD_AH - 0.012, f"end of life: {EOL_THRESHOLD_AH} Ah", va="top",
            fontsize=fontsize - 1, color="#666666")
    ax.set(xlabel="Discharge measurement number", ylabel="Capacity (Ah)")
    ax.legend(fontsize=fontsize - 1, frameon=False, loc="upper right", handlelength=1.5)


def _rest_panel(ax, table, marker_size=7):
    """Change in capacity against the rest before it, linear below 1 h, log above."""
    for battery in BATTERIES:
        g = table[table["battery_id"] == battery]
        d = g.dropna(subset=["rest_time_upper_bound_h", "capacity_change_mah"])
        ax.scatter(d["rest_time_upper_bound_h"], d["capacity_change_mah"], s=marker_size,
                   alpha=0.7, color=REPORT_COLORS.get(battery), linewidths=0,
                   label=battery + (" (test)" if battery == "B0018" else ""))
    ax.set_xscale("symlog", linthresh=1)  # linear below 1 h, logarithmic above
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.set(xlabel="Rest before the discharge (hours)", ylabel="Capacity change (mAh)")


def _tidy(ax, fontsize):
    ax.xaxis.label.set_size(fontsize)
    ax.yaxis.label.set_size(fontsize)
    ax.tick_params(labelsize=fontsize - 1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_data_overview(table, path, long_rest_h=10, fontsize=8):
    """Report Figure 1, drawn at print size (6.5 x 2.6 in): (a) capacity of every
    battery with long rests marked; (b) change in capacity against the rest before it."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.5, 2.6), constrained_layout=True,
                                     gridspec_kw={"width_ratios": [1.15, 1]})
    _capacity_panel(ax_a, table, long_rest_h, fontsize)
    _rest_panel(ax_b, table)
    ax_a.set_title("(a) Capacity history", fontsize=fontsize + 1, loc="left")
    ax_b.set_title("(b) Capacity change after a rest", fontsize=fontsize + 1, loc="left")
    for ax in (ax_a, ax_b):
        _tidy(ax, fontsize)
    _save(fig, path, dpi=300)


def plot_data_panel(table, path, panel, figsize, long_rest_h=10, fontsize=15):
    """One panel of report Figure 1 at slide size: panel "capacity" or "rest"."""
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    if panel == "capacity":
        _capacity_panel(ax, table, long_rest_h, fontsize, marker_size=45, line_width=2)
    else:
        _rest_panel(ax, table, marker_size=30)
        ax.set_xticks([0, 1, 10, 100], ["0", "1", "10", "100"])
        ax.legend(fontsize=fontsize - 1, frameon=False, loc="upper left", handletextpad=0.2)
    _tidy(ax, fontsize)
    _save(fig, path, dpi=200)


def plot_forecasts(table, predictions, battery, path, models=None):
    """Actual capacity with each model's forecasts, one panel per origin."""
    preds = predictions[predictions["battery_id"] == battery]
    if models is not None:
        preds = preds[preds["model"].isin(models)]
    origins = sorted(preds["origin_cycle"].unique())
    actual = table[table["battery_id"] == battery]

    fig, axes = plt.subplots(1, len(origins), figsize=(5 * len(origins), 4),
                             sharey=True, constrained_layout=True, squeeze=False)
    for ax, origin in zip(axes.flat, origins):
        ax.plot(actual["discharge_cycle"], actual["capacity_ah"], color="black",
                linewidth=1, label="Measured")
        ax.axvline(origin, color="gray", linestyle=":", label="Forecast origin")
        for (model, setting), g in preds[preds["origin_cycle"] == origin].groupby(["model", "setting"]):
            label = _label(model) if setting == "capacity_only" else f"{_label(model)} ({_label(setting)})"
            ax.plot(g["target_cycle"], g["predicted_capacity_ah"], label=label)
        ax.set(title=f"{battery}, origin {origin}", xlabel="Discharge measurement number")
    axes.flat[0].set_ylabel("Capacity (Ah)")
    axes.flat[-1].legend(fontsize=8)
    _save(fig, path)


def plot_rest_comparison(table, predictions, battery, path, model="ridge",
                         settings=("capacity_only", "future_rest_oracle"),
                         scoring_horizon=(20, 50), long_rest_h=10, fontsize=11,
                         figsize=None, title=True, dpi=200):
    """One model's forecasts with and without rest information, one panel per origin.

    Shades the scored horizons and marks measurements that follow a long rest,
    so the reader can see where knowing future rests changes the forecast.
    figsize, title and dpi let the report draw it at print size.
    """
    colors = {"capacity_only": "#257de0", "past_rest": "#00b894",
              "future_rest_oracle": "#f47230"}
    styles = {"capacity_only": "--", "past_rest": "-.", "future_rest_oracle": "-"}
    ink, muted = "#191919", "#666666"

    actual = table[table["battery_id"] == battery]
    preds = predictions[(predictions["battery_id"] == battery)
                        & (predictions["model"] == model)]
    origins = sorted(preds["origin_cycle"].unique())
    after_long_rest = actual[actual["rest_time_upper_bound_h"] > long_rest_h]

    fig, axes = plt.subplots(1, len(origins), figsize=figsize or (4.6 * len(origins), 4.2),
                             sharey=True, constrained_layout=True, squeeze=False)
    small = figsize is not None
    for ax, origin in zip(axes.flat, origins):
        lo, hi = origin + scoring_horizon[0], origin + scoring_horizon[1]
        ax.axvspan(lo, hi, color="#eeeeee", zorder=0,
                   label=f"Scored: {scoring_horizon[0]}–{scoring_horizon[1]} ahead")
        ax.plot(actual["discharge_cycle"], actual["capacity_ah"], color=ink,
                linewidth=0.9 if small else 1.2, label="Measured capacity", zorder=2)
        ax.scatter(after_long_rest["discharge_cycle"], after_long_rest["capacity_ah"],
                   s=10 if small else 28, color=ink, marker="^", zorder=3,
                   label=f"After a rest > {long_rest_h} h")
        ax.axvline(origin, color=muted, linestyle=":", linewidth=1.2)
        if not small:
            ax.text(origin - 1, 1.83, "forecast\nmade here", ha="right", va="top",
                    fontsize=fontsize - 2, color=muted)

        for setting in settings:
            g = preds[(preds["origin_cycle"] == origin) & (preds["setting"] == setting)]
            scored = g[g["horizon"].between(*scoring_horizon)]
            rmse = 1000 * ((scored["predicted_capacity_ah"] - scored["actual_capacity_ah"]) ** 2).mean() ** 0.5
            ax.plot(g["target_cycle"], g["predicted_capacity_ah"], color=colors[setting],
                    linestyle=styles[setting], linewidth=1.5 if small else 2, zorder=4,
                    label=f"Forecast: {_label(setting)}")
            ax.text(0.98, 0.97 - (0.09 if small else 0.07) * settings.index(setting),
                    f"{_label(setting).split(',')[0]}: {rmse:.0f} mAh" if small
                    else f"{_label(setting)}: {rmse:.0f} mAh",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=fontsize - (1 if small else 2), color=ink, zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6) if small else None)

        ax.set_title(f"From measurement {origin}" if small else f"Forecast from measurement {origin}",
                     fontsize=fontsize + 1, color=ink)
        ax.set_xlabel("Discharge measurement number", fontsize=fontsize, color=ink)
        ax.set_xlim(0, actual["discharge_cycle"].max() + 2)
        ax.tick_params(labelsize=fontsize - 1, colors=muted)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes.flat[0].set_ylabel("Capacity (Ah)", fontsize=fontsize, color=ink)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3 if small else len(labels),
               frameon=False, fontsize=fontsize - 1, columnspacing=1.0 if small else 2.0,
               handlelength=1.6 if small else 2.0)
    if title:
        fig.suptitle(f"{battery}: {_label(model)} forecasts with and without future rest times "
                     "(error in mAh, top right)", fontsize=fontsize + 1, color=ink)
    _save(fig, path, dpi=dpi)


def plot_models_comparison(table, predictions, battery, path, models=("ridge", "boosted_trees"),
                           settings=("capacity_only", "future_rest_oracle"),
                           scoring_horizon=(20, 50), long_rest_h=10, fontsize=8,
                           figsize=(6.5, 4.0), dpi=300):
    """Report figure: one row per model, one column per origin, forecasts with and without
    future rest; RMSE (mAh) over the scored horizons at top right of each panel."""
    colors = {"capacity_only": "#257de0", "future_rest_oracle": "#f47230"}
    styles = {"capacity_only": "--", "future_rest_oracle": "-"}
    ink, muted = "#191919", "#666666"
    actual = table[table["battery_id"] == battery]
    after_long_rest = actual[actual["rest_time_upper_bound_h"] > long_rest_h]
    origins = sorted(predictions["origin_cycle"].unique())
    fig, axes = plt.subplots(len(models), len(origins), figsize=figsize, sharex=True, sharey=True,
                             constrained_layout=True, squeeze=False)
    for r, model in enumerate(models):
        preds = predictions[(predictions["battery_id"] == battery) & (predictions["model"] == model)]
        for c, origin in enumerate(origins):
            ax = axes[r, c]
            ax.axvspan(origin + scoring_horizon[0], origin + scoring_horizon[1], color="#eeeeee",
                       zorder=0, label=f"Scored: {scoring_horizon[0]}–{scoring_horizon[1]} ahead")
            ax.plot(actual["discharge_cycle"], actual["capacity_ah"], color=ink, linewidth=0.8,
                    label="Measured capacity", zorder=2)
            ax.scatter(after_long_rest["discharge_cycle"], after_long_rest["capacity_ah"], s=8,
                       color=ink, marker="^", zorder=3, label=f"After a rest > {long_rest_h} h")
            ax.axvline(origin, color=muted, linestyle=":", linewidth=1)
            for i, setting in enumerate(settings):
                g = preds[(preds["origin_cycle"] == origin) & (preds["setting"] == setting)]
                scored = g[g["horizon"].between(*scoring_horizon)]
                rmse = 1000 * ((scored["predicted_capacity_ah"]
                                - scored["actual_capacity_ah"]) ** 2).mean() ** 0.5
                ax.plot(g["target_cycle"], g["predicted_capacity_ah"], color=colors[setting],
                        linestyle=styles[setting], linewidth=1.3, zorder=4,
                        label=f"Forecast: {_label(setting)}")
                ax.text(0.98, 0.97 - 0.11 * i, f"{_label(setting).split(',')[0]}: {rmse:.0f} mAh",
                        transform=ax.transAxes, ha="right", va="top", fontsize=fontsize - 1,
                        color=ink, zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
            if r == 0:
                ax.set_title(f"From measurement {origin}", fontsize=fontsize + 1, color=ink)
            if r == len(models) - 1:
                ax.set_xlabel("Discharge measurement number", fontsize=fontsize, color=ink)
            if c == 0:
                ax.set_ylabel(f"{_label(model)}\nCapacity (Ah)", fontsize=fontsize, color=ink)
            ax.set_xlim(0, actual["discharge_cycle"].max() + 2)
            ax.tick_params(labelsize=fontsize - 1, colors=muted)
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False,
               fontsize=fontsize - 1, columnspacing=1.0, handlelength=1.6)
    _save(fig, path, dpi=dpi)


def plot_baselines_slide(table, predictions, battery, path, scoring_horizon=(20, 50),
                         long_rest_h=10, fontsize=14, figsize=(15, 4.0)):
    """Baseline forecasts in the same style as the rest comparison, sized for a slide."""
    colors = {"persistence": "#8c8c8c", "linear_trend": "#9D7BB8",
              "exponential_trend": "#2a9d8f"}
    styles = {"persistence": ":", "linear_trend": "--", "exponential_trend": "-"}
    ink, muted = "#191919", "#666666"
    actual = table[table["battery_id"] == battery]
    preds = predictions[predictions["battery_id"] == battery]
    after_long_rest = actual[actual["rest_time_upper_bound_h"] > long_rest_h]
    origins = sorted(preds["origin_cycle"].unique())
    fig, axes = plt.subplots(1, len(origins), figsize=figsize, sharey=True,
                             constrained_layout=True, squeeze=False)
    for ax, origin in zip(axes.flat, origins):
        ax.axvspan(origin + scoring_horizon[0], origin + scoring_horizon[1], color="#eeeeee",
                   zorder=0, label=f"Scored: {scoring_horizon[0]}–{scoring_horizon[1]} ahead")
        ax.plot(actual["discharge_cycle"], actual["capacity_ah"], color=ink, linewidth=0.9,
                label="Measured capacity", zorder=2)
        ax.scatter(after_long_rest["discharge_cycle"], after_long_rest["capacity_ah"], s=10,
                   color=ink, marker="^", zorder=3, label=f"After a rest > {long_rest_h} h")
        ax.axvline(origin, color=muted, linestyle=":", linewidth=1.2)
        for model in colors:
            g = preds[(preds["origin_cycle"] == origin) & (preds["model"] == model)]
            ax.plot(g["target_cycle"], g["predicted_capacity_ah"], color=colors[model],
                    linestyle=styles[model], linewidth=2, zorder=4, label=_label(model))
        ax.set_title(f"From measurement {origin}", fontsize=fontsize + 1, color=ink)
        ax.set_xlabel("Discharge measurement number", fontsize=fontsize, color=ink)
        ax.set_xlim(0, actual["discharge_cycle"].max() + 2)
        ax.tick_params(labelsize=fontsize - 1, colors=muted)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes.flat[0].set_ylabel("Capacity (Ah)", fontsize=fontsize, color=ink)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False,
               fontsize=fontsize - 1, columnspacing=1.2, handlelength=1.8)
    _save(fig, path, dpi=200)


def _save(fig, path, dpi=200):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
