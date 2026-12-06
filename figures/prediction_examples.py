"""Paper Figure 5: cohort-mean measured and predicted V̇O₂ over time, with the residual
below, per protocol (group averages as in Hedge et al.). Predictions are the WR-only model's in the
pooled LOSO run (`A1_pooled`), seed-averaged, for held-out participants (`summary/predictions_seedavg.parquet`).

Every second is averaged across the cohort's participants on the visit clock; the shaded bands are ± 1 SD across
participants. All protocols but the Ramp share one timing per cohort. Ramps are aligned at their onset (the first
exercise second in the training cache, shifted to the nominal 360 s) and cut where the cohort's shortest ramp ends
A second is shown when at least `MIN_SHARE` of the protocol's participants have it in the shared
evaluation mask; other seconds stay gaps. Residual = predicted − measured. The RMSE in each title is the mean ± SD of
the participants' seed-averaged visit RMSE. Every panel uses the same time, V̇O₂ and residual
scales.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figures.study_design import PROTOCOLS, TIME_MAX_S, TIME_TICKS_MIN
from figures.style import (COHORT_LABELS, DOUBLE_COLUMN_MM, GRID, INK, INK_2, INK_3, PAPER_ROOT, PREDICTED_COLOR,
                           RC_PARAMS, TITLE_SIZE_PT, mm_to_inch, save)
from pipeline.evaluate import RAMP_PROTOCOL, SEEDAVG_PREDICTIONS_NAME, SUMMARY_NAME, VISIT_METRICS_SEEDAVG_NAME
from pipeline.prepare.grid import EXERCISE
from pipeline.residuals import cache_work_rate
from pipeline.runs import A1_POOLED
from pipeline.train import RUNS_ROOT

logger = logging.getLogger(__name__)

FIGURE_NAME = "prediction_examples"
CONFIG = "WR"
PREDICTION_COLUMNS = ["fold", "cohort", "protocol", "visit_id", "t_s", "vo2_true", "vo2_pred"]
SERIES = ("vo2_true", "vo2_pred", "residual")
RAMP_ONSET_S = 360  # nominal ramp onset: 2 min rest + 4 min at 30 W
MIN_SHARE = 0.5  # fewer participants than this share at a second → gap, so a few visits cannot carry the mean
VO2_STEP = 1000  # mL·min⁻¹; the shared V̇O₂ axis limit is rounded out to this
RESIDUAL_LIMIT = 500  # mL·min⁻¹; fixed ± residual axis
MEASURED_PT, PREDICTED_PT, RESIDUAL_PT = 0.7, 0.9, 0.6
BAND_ALPHA = {"vo2_true": 0.12, "vo2_pred": 0.18, "residual": 0.18}
SERIES_COLORS = {"vo2_true": INK, "vo2_pred": PREDICTED_COLOR, "residual": INK_2}
TRACE_RATIO, RESIDUAL_RATIO, GAP_RATIO = 3.0, 1.1, 0.95  # gridspec rows per protocol: trace, residual, title gap
BLOCK_HEIGHT_MM, TOP_MM, BOTTOM_MM = 41.0, 16.0, 10.0
COLUMN_TITLE_Y = 1.3  # axes fraction above a column's first trace; clears the protocol title and the legend
UNIT = r"mL·min$^{-1}$"
VO2_LABEL, RESIDUAL_LABEL = r"$\dot{V}$O$_2$ (" + UNIT + ")", "Residual"
GRID_MARGINS = {"left": 0.085, "right": 0.985, "wspace": 0.14, "hspace": 0.12}


def read_predictions(run_id: str = A1_POOLED.run_id, runs_root: Path = RUNS_ROOT) -> pd.DataFrame:
    """The WR-only seed-averaged predictions of every visit in `run_id`, with the residual."""
    path = runs_root / run_id / SUMMARY_NAME / SEEDAVG_PREDICTIONS_NAME
    predictions = pd.read_parquet(path, columns=PREDICTION_COLUMNS, filters=[("config_id", "==", CONFIG)])
    if predictions.empty:
        raise ValueError(f"{path}: no {CONFIG} predictions")
    return predictions.assign(residual=predictions["vo2_pred"] - predictions["vo2_true"])


def ramp_onsets(predictions: pd.DataFrame, run_id: str = A1_POOLED.run_id,
                runs_root: Path = RUNS_ROOT) -> pd.Series:
    """First exercise second of every Ramp visit (index visit_id), from the run's training cache."""
    ramps = predictions.loc[predictions["protocol"] == RAMP_PROTOCOL, ["fold", "visit_id"]].drop_duplicates()
    grid = cache_work_rate(run_id, ramps, runs_root=runs_root)
    onsets = grid[grid["phase_code"] == EXERCISE].groupby("visit_id")["t_s"].min()
    missing = sorted(set(ramps["visit_id"]) - set(onsets.index))
    if missing:
        raise ValueError(f"{run_id}: no exercise seconds in the cache for ramps {missing}")
    off = onsets[onsets != RAMP_ONSET_S]
    if len(off):
        logger.info("Figure 5: %d ramp onsets differ from %d s and are shifted onto it: %s", len(off), RAMP_ONSET_S,
                    off.to_dict())
    return onsets


def align(predictions: pd.DataFrame, onsets: pd.Series) -> pd.DataFrame:
    """`t_plot` = the visit clock; ramps shifted so onset = RAMP_ONSET_S and cut at the cohort's shortest ramp."""
    is_ramp = predictions["protocol"] == RAMP_PROTOCOL
    shift = (RAMP_ONSET_S - predictions["visit_id"].map(onsets)).where(is_ramp, 0)
    aligned = predictions.assign(t_plot=predictions["t_s"] + shift.astype(np.int64))
    ramp_ends = aligned[is_ramp].groupby(["cohort", "visit_id"])["t_plot"].max().groupby("cohort").min()
    logger.info("Figure 5: ramps cut at the shortest ramp's end (s on the visit clock): %s", ramp_ends.to_dict())
    keep = ~is_ramp | (aligned["t_plot"] <= aligned["cohort"].map(ramp_ends))
    return aligned[keep]


def cohort_means(aligned: pd.DataFrame) -> pd.DataFrame:
    """Per cohort, protocol and second: n, mean and SD across participants of each series; gaps as NaN rows."""
    n_people = aligned.groupby(["cohort", "protocol"])["visit_id"].nunique().rename("n_people")
    grouped = aligned.groupby(["cohort", "protocol", "t_plot"])[list(SERIES)].agg(["mean", "std", "count"])
    stats = (grouped.set_axis([f"{series}_{stat}" for series, stat in grouped.columns], axis=1)
             .reset_index().join(n_people, on=["cohort", "protocol"]))
    shown = stats[stats["vo2_true_count"] >= MIN_SHARE * stats["n_people"]]
    frames = []
    for (cohort, protocol), group in shown.groupby(["cohort", "protocol"]):
        seconds = pd.RangeIndex(group["t_plot"].min(), group["t_plot"].max() + 1, name="t_plot")
        frames.append(group.set_index("t_plot").reindex(seconds).reset_index()
                      .assign(cohort=cohort, protocol=protocol))
    return pd.concat(frames, ignore_index=True)


def protocol_rmse(run_id: str = A1_POOLED.run_id, runs_root: Path = RUNS_ROOT) -> pd.DataFrame:
    """Per cohort and protocol: n participants and mean ± SD of the WR-only seed-averaged visit RMSE."""
    metrics = pd.read_csv(runs_root / run_id / SUMMARY_NAME / VISIT_METRICS_SEEDAVG_NAME)
    rows = metrics[metrics["config_id"] == CONFIG]
    if rows.empty:
        raise ValueError(f"{run_id}: no {CONFIG} rows in {VISIT_METRICS_SEEDAVG_NAME}")
    return rows.groupby(["cohort", "protocol"])["rmse"].agg(["count", "mean", "std"])


def _round_up(value: float, step: int) -> int:
    return int(math.ceil(value / step) * step)


def _band(ax: Axes, block: pd.DataFrame, series: str, linewidth: float, zorder: int) -> None:
    mean, sd = block[f"{series}_mean"], block[f"{series}_std"]
    color = SERIES_COLORS[series]
    ax.fill_between(block["t_plot"], mean - sd, mean + sd, color=color, alpha=BAND_ALPHA[series], linewidth=0,
                    zorder=zorder)
    ax.plot(block["t_plot"], mean, color=color, linewidth=linewidth, zorder=zorder + 1)


def _draw_trace(ax: Axes, block: pd.DataFrame, vo2_max: int) -> None:
    _band(ax, block, "vo2_true", MEASURED_PT, zorder=2)
    _band(ax, block, "vo2_pred", PREDICTED_PT, zorder=4)
    ax.set_ylim(0, vo2_max)
    ax.set_yticks(range(VO2_STEP, vo2_max + 1, VO2_STEP))  # no 0 label: it would collide with the residual's top
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.tick_params(labelbottom=False)


def _draw_residual(ax: Axes, block: pd.DataFrame, residual_max: int) -> None:
    ax.axhline(0, color=INK_3, linewidth=0.5, zorder=1)
    _band(ax, block, "residual", RESIDUAL_PT, zorder=2)
    ax.set_ylim(-residual_max, residual_max)
    ax.set_yticks([-residual_max, 0, residual_max])
    ax.set_xlim(0, TIME_MAX_S)
    ax.set_xticks([m * 60 for m in TIME_TICKS_MIN], [str(m) for m in TIME_TICKS_MIN])


def _block_title(ax: Axes, protocol: str, rmse: pd.Series) -> None:
    title = ax.text(0, 1.06, protocol, transform=ax.transAxes, weight="bold", va="bottom")
    ax.annotate(f"n = {rmse['count']:.0f} · RMSE {rmse['mean']:.0f} ± {rmse['std']:.0f} {UNIT}", xy=(1, 0),
                xycoords=title, xytext=(4, 0), textcoords="offset points", va="bottom", color=INK_2)


def _legend_handles() -> list[Line2D | Patch]:
    return [Line2D([], [], color=INK, linewidth=MEASURED_PT * 1.5, label="Measured"),
            Line2D([], [], color=PREDICTED_COLOR, linewidth=PREDICTED_PT * 1.5, label=f"Predicted ({CONFIG} only)"),
            Line2D([], [], color=INK_2, linewidth=RESIDUAL_PT * 1.5, label="Residual (predicted − measured)"),
            Patch(facecolor=INK_3, alpha=0.3, linewidth=0, label="± 1 SD across participants")]


def _axis_limits(means: pd.DataFrame) -> tuple[int, int]:
    upper = np.nanmax([(means[f"{s}_mean"] + means[f"{s}_std"]).max() for s in ("vo2_true", "vo2_pred")])
    residual = np.nanmax((means["residual_mean"].abs() + means["residual_std"]).to_numpy())
    if residual > RESIDUAL_LIMIT:
        logger.warning("Figure 5: residual mean ± SD reaches %.0f mL·min⁻¹, beyond the ±%d axis; band clipped",
                       residual, RESIDUAL_LIMIT)
    return _round_up(upper, VO2_STEP), RESIDUAL_LIMIT


def _draw(fig: Figure, means: pd.DataFrame, rmse: pd.DataFrame) -> None:
    n_rows = max(len(p) for p in PROTOCOLS.values())
    ratios = [r for _ in range(n_rows) for r in (TRACE_RATIO, RESIDUAL_RATIO, GAP_RATIO)][:-1]
    height_mm = n_rows * BLOCK_HEIGHT_MM + TOP_MM + BOTTOM_MM
    grid = fig.add_gridspec(len(ratios), len(PROTOCOLS), height_ratios=ratios, top=1 - TOP_MM / height_mm,
                            bottom=BOTTOM_MM / height_mm, **GRID_MARGINS)
    vo2_max, residual_max = _axis_limits(means)
    for col, (cohort, protocols) in enumerate(PROTOCOLS.items()):
        for row, protocol in enumerate(protocols):
            block = means[(means["cohort"] == cohort) & (means["protocol"] == protocol)]
            if block.empty:
                raise ValueError(f"Figure 5: no cohort means for {cohort} {protocol}")
            trace = fig.add_subplot(grid[3 * row, col])
            residual = fig.add_subplot(grid[3 * row + 1, col], sharex=trace)
            _draw_trace(trace, block, vo2_max)
            _draw_residual(residual, block, residual_max)
            _block_title(trace, protocol, rmse.loc[(cohort, protocol)])
            for ax in (trace, residual):
                ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                trace.set_ylabel(VO2_LABEL)
                residual.set_ylabel(RESIDUAL_LABEL)
            if row == len(protocols) - 1:
                residual.set_xlabel("time (min)")
            if row == 0:
                trace.text(0, COLUMN_TITLE_Y, f"{COHORT_LABELS[cohort]}, mean ± SD", transform=trace.transAxes,
                           weight="bold", size=TITLE_SIZE_PT, va="bottom")


def write_prediction_examples(out_dir: Path = PAPER_ROOT, runs_root: Path = RUNS_ROOT) -> tuple[Path, Path]:
    """Figure → `<out_dir>/prediction_examples.{pdf,png}`, plus the plotted cohort means per second (the figure's
    source data) → `prediction_examples.csv`."""
    predictions = read_predictions(runs_root=runs_root)
    means = cohort_means(align(predictions, ramp_onsets(predictions, runs_root=runs_root)))
    out_dir.mkdir(parents=True, exist_ok=True)
    means.to_csv(out_dir / f"{FIGURE_NAME}.csv", index=False)
    rmse = protocol_rmse(runs_root=runs_root)
    n_rows = max(len(p) for p in PROTOCOLS.values())
    size = (mm_to_inch(DOUBLE_COLUMN_MM), mm_to_inch(n_rows * BLOCK_HEIGHT_MM + TOP_MM + BOTTOM_MM))
    with plt.rc_context(RC_PARAMS):
        fig = plt.figure(figsize=size)
        _draw(fig, means, rmse)
        fig.legend(handles=_legend_handles(), loc="upper left", bbox_to_anchor=(GRID_MARGINS["left"], 0.998),
                   frameon=False, ncol=4, handletextpad=0.5, columnspacing=1.8, borderaxespad=0, labelcolor=INK_2)
        paths = save(fig, FIGURE_NAME, out_dir)
        plt.close(fig)
    return paths
