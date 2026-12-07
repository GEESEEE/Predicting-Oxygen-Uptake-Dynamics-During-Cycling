"""Display item 2 (paper Figure 1): study design. A = work-rate profiles of the 7 protocols, one participant per
cohort, on a relative intensity scale; B = the training and test data of every analysis (Aim 1, 2a, 2b, 2c).

Panel A reads the ideal work rate from the processed cache that `A1_pooled` trained on, never
rebuilt. Relative intensity = WR / GET power below GET and 1 + (WR - GET) / (peak - GET) above it, so GET = 1 and
peak power = 2 on every panel. GET power is the protocol GET (`inventory/reference/get_power.csv`), the value the
xml loads were set from, so GET-level loads land on 1 exactly (the unrounded sheet value differs by ≤ 1 W); peak power
comes from `figures.table1`. On that piecewise scale a linear ramp bends at GET, so by default (`ramp="linear"`) the
Ramp row is drawn on a scale linear in watts instead (0 W = 0, peak = 2, same ticks in both columns, no GET tick), with
GET marked as a dot on the ramp line: straight, and GET at the right time. Older versions: `ramp="straight"` (`*_v1`
files) draws the ramp on the piecewise scale as one straight line from its onset to its end level, so the time at
which it crosses GET is not exact; `ramp="bent"` (`*_v2` files) keeps the bend.
Panel B is a schematic of the Aim 1 and Aim 2 analyses as flow rows ("training data → test data"), with one flow
per left-out condition in 2a and 2b.

Written three ways: A and B together (`study_design`), and each panel alone without a panel letter
(`study_design_profiles`, `study_design_structure`), so the paper can use one figure or two.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import SubFigure
from matplotlib.patches import Rectangle

from figures.style import (BAND, COHORT_COLORS, COHORT_LABELS, DOUBLE_COLUMN_MM, GRID, INK, INK_2, INK_3,
                           LINE_WIDTH_PT, PANEL_LABEL_SIZE_PT, PAPER, PAPER_ROOT, RC_PARAMS, TITLE_SIZE_PT,
                           mm_to_inch, save)
from figures.table1 import read_characteristics
from pipeline.prepare.grid import EXERCISE, REST, WARMUP
from pipeline.residuals import cache_work_rate, read_get_power
from pipeline.runs import A1_POOLED
from pipeline.train import RUNS_ROOT

FIGURE_NAME = "study_design"
PROFILES_FIGURE_NAME, STRUCTURE_FIGURE_NAME = "study_design_profiles", "study_design_structure"
LINEAR_RAMP, STRAIGHT_RAMP, BENT_RAMP = "linear", "straight", "bent"
RAMP_SUFFIXES = {  # file-name suffix per ramp drawing; see the module docstring
    LINEAR_RAMP: "",  # Ramp row watt-linear, GET as a dot on the line
    STRAIGHT_RAMP: "_v1",  # piecewise scale, ramp redrawn straight
    BENT_RAMP: "_v2",  # piecewise scale, ramp bends at GET
}
GET_MARKER_SIZE_PT = 3
GET_LABEL_OFFSET_PT = (-2, 2)
EXAMPLE_PARTICIPANTS = {"Gies": "G01", "Lucas": "L01"}
PROTOCOLS = {"Gies": ("Ramp", "Easy", "Medium", "Hard"), "Lucas": ("Ramp", "PRBS", "Interval", "Step")}
PROTOCOL_NOTES = {
    "Ramp": r"20–35 W·min$^{-1}$ to task failure",
    "Easy": "PRBS 25 W ↔ 90 % GET",
    "Medium": "PRBS 25 W ↔ Δ30 %",
    "Hard": "PRBS GET ↔ Δ30 %",
    "PRBS": "PRBS 25 W ↔ Δ40 %, 30-s bits",
    "Interval": "10 × (2 min 25 W + 1 min Δ70 %)",
    "Step": "80 % GET → Δ30 % → 80 % GET → Δ60 % → 25 W → 60 % GET",
}
TIME_MAX_S = 2250
TIME_TICKS_MIN = (0, 10, 20, 30)
RELATIVE_MAX = 2.15
GET_LEVEL, PEAK_LEVEL = 1.0, 2.0
RAMP_PROTOCOL = "Ramp"
PROFILE_FILL_ALPHA = 0.12
BAND_LABEL_X_S = 15
PANEL_A_HEIGHT_MM = 92
PANEL_A_GRID = {"left": 0.07, "right": 0.98, "top": 0.86, "bottom": 0.11, "hspace": 0.75, "wspace": 0.12}

# Panel B: every row reads "training data → test data"; 2a and 2b draw one flow per
# left-out condition. A cell is (cohort, protocol, state).
Cell = tuple[str, str, str]
Flow = tuple[tuple[Cell, ...], tuple[Cell, ...]]  # (training cells, test cells)
TRAIN, SUBSAMPLED, LEFT_OUT, TEST = "train", "subsampled", "left out", "test"
PROTOCOL_LETTERS = {"Ramp": "R", "Easy": "E", "Medium": "M", "Hard": "H", "PRBS": "P", "Interval": "I", "Step": "S"}
AIM_2A_PROTOCOLS = ("Easy", "Medium", "Hard")  # the Gies Ramp is not used in 2a


@dataclass(frozen=True)
class FlowRow:
    label: str
    note: str
    flows: tuple[Flow, ...]
    participants: str  # train → test


def _cells(cohort: str, protocols: tuple[str, ...], state: str) -> tuple[Cell, ...]:
    return tuple((cohort, p, state) for p in protocols)


def _loso_row(label: str, note: str, cohorts: tuple[str, ...], participants: str) -> FlowRow:
    train = tuple(c for cohort in cohorts for c in _cells(cohort, PROTOCOLS[cohort], TRAIN))
    test = tuple(c for cohort in cohorts for c in _cells(cohort, PROTOCOLS[cohort], TEST))
    return FlowRow(label, note, ((train, test),), participants)


def _left_out_rows(cohort: str, protocols: tuple[str, ...], participants: str) -> tuple[FlowRow, FlowRow]:
    unseen = tuple((tuple((cohort, p, LEFT_OUT if p == out else TRAIN) for p in protocols), ((cohort, out, TEST),))
                   for out in protocols)
    seen = tuple((_cells(cohort, protocols, SUBSAMPLED), ((cohort, out, TEST),)) for out in protocols)
    return (FlowRow("Unseen", "left out of training (grey)", unseen, participants),
            FlowRow("Seen", "subsampled to the unseen size", seen, participants))


def _cohort_number(cohort: str) -> str:
    return COHORT_LABELS[cohort].split()[-1]


def _transfer(source: str, target: str) -> str:
    return f"{_cohort_number(source)} → {_cohort_number(target)}"


def _transfer_row(source: str, target: str, participants: str) -> FlowRow:
    flow = (_cells(source, PROTOCOLS[source], TRAIN), _cells(target, PROTOCOLS[target], TEST))
    return FlowRow(_transfer(source, target), f"vs within cohort {_cohort_number(target)}", (flow,), participants)


FLOW_GROUPS: tuple[tuple[str, tuple[FlowRow, ...]], ...] = (
    ("Aim 1 · leave one participant out", (
        _loso_row("Pooled", "main analysis", ("Gies", "Lucas"), "26 → 1"),
        _loso_row(f"Within cohort {_cohort_number('Gies')}", f"reference for {_transfer('Lucas', 'Gies')}",
                  ("Gies",), "13 → 1"),
        _loso_row(f"Within cohort {_cohort_number('Lucas')}", f"reference for {_transfer('Gies', 'Lucas')}",
                  ("Lucas",), "12 → 1"))),
    (f"Aim 2a · unseen PRBS intensity (cohort {_cohort_number('Gies')}; Ramp not used)",
     _left_out_rows("Gies", AIM_2A_PROTOCOLS, "13 → 1")),
    (f"Aim 2b · unseen protocol (cohort {_cohort_number('Lucas')})",
     _left_out_rows("Lucas", PROTOCOLS["Lucas"], "12 → 1")),
    ("Aim 2c · unseen cohort (no size matching)", (
        _transfer_row("Gies", "Lucas", "14 → 13"), _transfer_row("Lucas", "Gies", "13 → 14"))),
)
CELL_MM, CELL_GAP_MM, COHORT_GAP_MM = 3.8, 0.6, 1.0
ARROW_START_MM, ARROW_END_MM, TEST_OFFSET_MM = 1.2, 6.4, 7.6  # from the end of the training cells
FLOW_GAP_MM = 4.0
LABEL_X_MM, FLOW_X0_MM, PARTICIPANTS_X_MM = 6.0, 46.0, 186.0
HEADER_MM, GROUP_MM, ROW_MM, GROUP_GAP_MM = 9.0, 5.5, 7.5, 2.0
HEADER_Y_MM, GROUP_LABEL_DY_MM, GROUP_RULE_DY_MM = 5.0, 2.2, 3.8
LABEL_DY_MM, NOTE_DY_MM = 1.2, 4.2  # row label and its note, from the top of the cells
LEGEND_GAP_MM, KEY_GAP_MM, LEGEND_BOTTOM_MM = 2.0, 6.5, 3.0
NOTE_SIZE_PT, LETTER_SIZE_PT = 6, 5.5
SUBSAMPLED_ALPHA = 0.3
TEST_EDGE_PT, ARROW_LINE_PT, ARROW_HEAD = 0.8, 0.5, 4
LEGEND_TEXT_GAP_MM = 1.5
LEGEND_ITEMS = (  # x (mm), cells (cohort, state), label; x positions checked on the rendered figure
    (LABEL_X_MM, (("Gies", TRAIN), ("Lucas", TRAIN)), "training data"),
    (40.0, (("Gies", SUBSAMPLED), ("Lucas", SUBSAMPLED)), "subsampled to the unseen size"),
    (90.0, (("Gies", TEST),), "test data (held-out participant)"),
    (145.0, (("Gies", LEFT_OUT),), "left out / not used"),
)
PROTOCOL_KEY_X_MM = (LABEL_X_MM, 96.0)
PANEL_B_HEIGHT_MM = (HEADER_MM + sum(GROUP_MM + GROUP_GAP_MM + ROW_MM * len(rows) for _, rows in FLOW_GROUPS)
                     + LEGEND_GAP_MM + CELL_MM + KEY_GAP_MM + LEGEND_BOTTOM_MM)


def relative_intensity(wr_w: np.ndarray, get_w: float, peak_w: float) -> np.ndarray:
    """GET = 1, peak power = 2: below GET a fraction of GET power, above it 1 + the Δ fraction (in power)."""
    if not 0 < get_w < peak_w:
        raise ValueError(f"need 0 < GET ({get_w} W) < peak power ({peak_w} W)")
    return np.where(wr_w <= get_w, wr_w / get_w, GET_LEVEL + (wr_w - get_w) / (peak_w - get_w))


def linear_intensity(wr_w: np.ndarray, get_w: float, peak_w: float) -> tuple[np.ndarray, float]:
    """Scale linear in watts with 0 W = 0 and peak power = 2; returns the levels and where GET falls on it."""
    if not 0 < get_w < peak_w:
        raise ValueError(f"need 0 < GET ({get_w} W) < peak power ({peak_w} W)")
    return PEAK_LEVEL * wr_w / peak_w, PEAK_LEVEL * get_w / peak_w


def straight_ramp(t_s: np.ndarray, relative: np.ndarray, phase_code: np.ndarray) -> np.ndarray:
    """The exercise phase redrawn as one line from its first to its last relative level (rest, warm-up kept)."""
    exercise = np.flatnonzero(phase_code == EXERCISE)
    if exercise.size < 2:
        raise ValueError(f"need ≥ 2 exercise seconds to straighten a ramp, got {exercise.size}")
    ends = exercise[[0, -1]]
    straightened = relative.copy()
    straightened[exercise] = np.interp(t_s[exercise], t_s[ends], relative[ends])
    return straightened


def example_work_rates(run_id: str = A1_POOLED.run_id, runs_root: Path = RUNS_ROOT) -> pd.DataFrame:
    """`visit_id, t_s, phase_code, wr` for the example participants' visits, from the run's training cache."""
    wanted = pd.DataFrame([{"fold": pid, "visit_id": f"{pid}_{protocol}"}
                           for cohort, pid in EXAMPLE_PARTICIPANTS.items() for protocol in PROTOCOLS[cohort]])
    return cache_work_rate(run_id, wanted, runs_root=runs_root)


def _phase_span(visit: pd.DataFrame, phase_code: int) -> tuple[float, float]:
    seconds = visit.loc[visit["phase_code"] == phase_code, "t_s"]
    if seconds.empty:
        raise ValueError(f"{visit['visit_id'].iloc[0]}: no seconds of phase {phase_code} in the cache")
    return float(seconds.min()), float(seconds.max()) + 1


def _profile_axes(ax: Axes, visit: pd.DataFrame, protocol: str, color: str, is_band_labelled: bool,
                  get_level: float | None = GET_LEVEL) -> None:
    """`get_level=None`: no GET gridline or tick (the v3 Ramp row, whose GET is marked on the line instead)."""
    for phase_code in (REST, WARMUP):
        start, stop = _phase_span(visit, phase_code)
        ax.axvspan(start, stop, color=BAND, linewidth=0, zorder=0)
    if is_band_labelled:  # the 2-min rest band is too narrow for its own label
        ax.text(BAND_LABEL_X_S, RELATIVE_MAX * 0.97, "rest, warm-up", ha="left", va="top", color=INK_3)
    levels = (PEAK_LEVEL,) if get_level is None else (get_level, PEAK_LEVEL)
    for level in levels:
        ax.axhline(level, color=GRID, linewidth=0.5, zorder=0)
    t, rel = visit["t_s"].to_numpy(), visit["relative"].to_numpy()
    ax.fill_between(t, rel, step="post", color=color, alpha=PROFILE_FILL_ALPHA, linewidth=0)
    ax.plot(t, rel, drawstyle="steps-post", color=color, linewidth=LINE_WIDTH_PT)
    title = ax.text(0, 1.06, protocol, transform=ax.transAxes, weight="bold", va="bottom")
    ax.annotate(PROTOCOL_NOTES[protocol], xy=(1, 0), xycoords=title, xytext=(4, 0), textcoords="offset points",
                va="bottom", color=INK_2)
    ax.set_xlim(0, TIME_MAX_S)
    ax.set_ylim(0, RELATIVE_MAX)
    ax.set_xticks([m * 60 for m in TIME_TICKS_MIN], [str(m) for m in TIME_TICKS_MIN])
    if get_level is None:
        ax.set_yticks([0, PEAK_LEVEL], ["0 W", "peak"])
    else:
        ax.set_yticks([0, get_level, PEAK_LEVEL], ["0 W", "GET", "peak"])
    ax.spines[["top", "right"]].set_visible(False)


def _draw_panel_a(subfig: SubFigure, work_rates: pd.DataFrame, characteristics: pd.DataFrame,
                  get_power: pd.DataFrame, letter: str | None = "A", ramp: str = LINEAR_RAMP) -> None:
    if ramp == LINEAR_RAMP:
        _draw_panel_a_linear_ramp(subfig, work_rates, characteristics, get_power, letter)
        return
    axes = subfig.subplots(4, 2, sharex=True, sharey=True, gridspec_kw=PANEL_A_GRID)
    for col, (cohort, pid) in enumerate(EXAMPLE_PARTICIPANTS.items()):
        n = int((characteristics["cohort"] == cohort).sum())
        axes[0, col].text(0, 1.55, f"{COHORT_LABELS[cohort]} (n = {n}), participant {pid}",
                          transform=axes[0, col].transAxes, weight="bold", size=TITLE_SIZE_PT)
        for row, protocol in enumerate(PROTOCOLS[cohort]):
            visit = work_rates[work_rates["visit_id"] == f"{pid}_{protocol}"].sort_values("t_s")
            if visit.empty:
                raise ValueError(f"{pid}_{protocol}: not in the cache")
            relative = relative_intensity(visit["wr"].to_numpy(), get_power.at[pid, "get_w"],
                                          characteristics.at[pid, "peak_power_w"])
            if protocol == RAMP_PROTOCOL and ramp == STRAIGHT_RAMP:
                relative = straight_ramp(visit["t_s"].to_numpy(), relative, visit["phase_code"].to_numpy())
            _profile_axes(axes[row, col], visit.assign(relative=relative), protocol, COHORT_COLORS[cohort],
                          is_band_labelled=(row == 0 and col == 0))
        axes[-1, col].set_xlabel("time (min)")
    if letter:
        subfig.text(0.005, 0.995, letter, weight="bold", size=PANEL_LABEL_SIZE_PT, va="top")


def _draw_panel_a_linear_ramp(subfig: SubFigure, work_rates: pd.DataFrame, characteristics: pd.DataFrame,
                              get_power: pd.DataFrame, letter: str | None) -> None:
    """Panel A with the Ramp row on a watt-linear scale (0 W to peak, same ticks in both columns) and GET marked on
    the ramp line itself; y shared per row so the Ramp row's ticks do not leak into the other rows."""
    axes = subfig.subplots(4, 2, sharex=True, sharey="row", gridspec_kw=PANEL_A_GRID)
    for col, (cohort, pid) in enumerate(EXAMPLE_PARTICIPANTS.items()):
        n = int((characteristics["cohort"] == cohort).sum())
        axes[0, col].text(0, 1.55, f"{COHORT_LABELS[cohort]} (n = {n}), participant {pid}",
                          transform=axes[0, col].transAxes, weight="bold", size=TITLE_SIZE_PT)
        get_w, peak_w = get_power.at[pid, "get_w"], characteristics.at[pid, "peak_power_w"]
        for row, protocol in enumerate(PROTOCOLS[cohort]):
            visit = work_rates[work_rates["visit_id"] == f"{pid}_{protocol}"].sort_values("t_s")
            if visit.empty:
                raise ValueError(f"{pid}_{protocol}: not in the cache")
            color = COHORT_COLORS[cohort]
            if protocol == RAMP_PROTOCOL:
                relative, get_level = linear_intensity(visit["wr"].to_numpy(), get_w, peak_w)
                _profile_axes(axes[row, col], visit.assign(relative=relative), protocol, color,
                              is_band_labelled=(row == 0 and col == 0), get_level=None)
                _mark_ramp_get(axes[row, col], visit, get_w, get_level, color)
            else:
                relative = relative_intensity(visit["wr"].to_numpy(), get_w, peak_w)
                _profile_axes(axes[row, col], visit.assign(relative=relative), protocol, color,
                              is_band_labelled=(row == 0 and col == 0))
        axes[-1, col].set_xlabel("time (min)")
    if letter:
        subfig.text(0.005, 0.995, letter, weight="bold", size=PANEL_LABEL_SIZE_PT, va="top")


def _mark_ramp_get(ax: Axes, visit: pd.DataFrame, get_w: float, get_level: float, color: str) -> None:
    """A dot where the ramp's exercise phase first reaches GET power, labelled "GET" to its upper left."""
    reached = visit[(visit["phase_code"] == EXERCISE) & (visit["wr"] >= get_w)]
    if reached.empty:
        raise ValueError(f"{visit['visit_id'].iloc[0]}: the ramp never reaches GET ({get_w} W)")
    t_get = float(reached["t_s"].iloc[0])
    ax.plot(t_get, get_level, "o", color=color, markersize=GET_MARKER_SIZE_PT, markeredgecolor=PAPER,
            markeredgewidth=0.5, zorder=3)
    ax.annotate("GET", xy=(t_get, get_level), xytext=GET_LABEL_OFFSET_PT, textcoords="offset points",
                ha="right", va="bottom", color=INK_2)


def _cell(ax: Axes, x: float, y: float, cohort: str, state: str, letter: str = "") -> None:
    """One protocol square: cohort colour (training), the same at 30 % (subsampled), white with an ink edge (test),
    or the band grey (left out / not used)."""
    color, letter_color = COHORT_COLORS[cohort], INK
    if state == TRAIN:
        ax.add_patch(Rectangle((x, y), CELL_MM, CELL_MM, facecolor=color, linewidth=0))
    elif state == SUBSAMPLED:
        ax.add_patch(Rectangle((x, y), CELL_MM, CELL_MM, facecolor=color, alpha=SUBSAMPLED_ALPHA, linewidth=0))
    elif state == TEST:
        ax.add_patch(Rectangle((x, y), CELL_MM, CELL_MM, facecolor=PAPER, edgecolor=INK, linewidth=TEST_EDGE_PT))
    elif state == LEFT_OUT:
        ax.add_patch(Rectangle((x, y), CELL_MM, CELL_MM, facecolor=BAND, linewidth=0))
        letter_color = INK_3
    else:
        raise ValueError(f"unknown cell state {state!r}")
    if letter:
        ax.text(x + CELL_MM / 2, y + CELL_MM / 2, letter, ha="center", va="center", size=LETTER_SIZE_PT,
                color=letter_color)


def _draw_cells(ax: Axes, x: float, y: float, cells: tuple[Cell, ...]) -> float:
    """Cells left to right, with an extra gap where the cohort changes; returns the x where the last cell ends."""
    previous = None
    for cohort, protocol, state in cells:
        if previous is not None and cohort != previous:
            x += COHORT_GAP_MM
        _cell(ax, x, y, cohort, state, PROTOCOL_LETTERS[protocol])
        x += CELL_MM + CELL_GAP_MM
        previous = cohort
    return x - CELL_GAP_MM


def _draw_flow(ax: Axes, x: float, y: float, flow: Flow) -> float:
    train, test = flow
    end = _draw_cells(ax, x, y, train)
    middle = y + CELL_MM / 2
    ax.annotate("", xy=(end + ARROW_END_MM, middle), xytext=(end + ARROW_START_MM, middle),
                arrowprops={"arrowstyle": "-|>", "color": INK_3, "linewidth": ARROW_LINE_PT,
                            "mutation_scale": ARROW_HEAD, "shrinkA": 0, "shrinkB": 0})
    return _draw_cells(ax, end + TEST_OFFSET_MM, y, test)


def _draw_row(ax: Axes, y: float, row: FlowRow) -> None:
    ax.text(LABEL_X_MM, y + LABEL_DY_MM, row.label, va="center")
    ax.text(LABEL_X_MM, y + NOTE_DY_MM, row.note, va="center", color=INK_2, size=NOTE_SIZE_PT)
    ax.text(PARTICIPANTS_X_MM, y + CELL_MM / 2, row.participants, ha="right", va="center")
    x = FLOW_X0_MM
    for flow in row.flows:
        x = _draw_flow(ax, x, y, flow) + FLOW_GAP_MM


def _flow_header(ax: Axes) -> None:
    ax.text(FLOW_X0_MM, HEADER_Y_MM, "training data  →  test data", va="center", color=INK_3)
    ax.text(PARTICIPANTS_X_MM, HEADER_Y_MM, "participants\ntrain → test", ha="right", va="center", color=INK_3,
            size=NOTE_SIZE_PT)


def _flow_legend(ax: Axes, y: float) -> None:
    for x, cells, label in LEGEND_ITEMS:
        for i, (cohort, state) in enumerate(cells):
            _cell(ax, x + i * (CELL_MM + CELL_GAP_MM), y, cohort, state)
        text_x = x + len(cells) * (CELL_MM + CELL_GAP_MM) - CELL_GAP_MM + LEGEND_TEXT_GAP_MM
        ax.text(text_x, y + CELL_MM / 2, label, va="center", color=INK_2)
    for x, cohort in zip(PROTOCOL_KEY_X_MM, PROTOCOLS):
        key = " · ".join(f"{PROTOCOL_LETTERS[p]} {p}" for p in PROTOCOLS[cohort])
        ax.text(x, y + KEY_GAP_MM, f"{COHORT_LABELS[cohort]}: {key}", va="center", color=INK_2)


def _draw_panel_b(subfig: SubFigure, letter: str | None = "B") -> None:
    ax = subfig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, DOUBLE_COLUMN_MM)
    ax.set_ylim(PANEL_B_HEIGHT_MM, 0)
    ax.set_axis_off()
    _flow_header(ax)
    y = HEADER_MM
    for heading, rows in FLOW_GROUPS:
        ax.text(LABEL_X_MM, y + GROUP_LABEL_DY_MM, heading, weight="bold", va="center")
        ax.plot((LABEL_X_MM, PARTICIPANTS_X_MM), (y + GROUP_RULE_DY_MM,) * 2, color=GRID, linewidth=0.5)
        y += GROUP_MM
        for row in rows:
            _draw_row(ax, y, row)
            y += ROW_MM
        y += GROUP_GAP_MM
    _flow_legend(ax, y + LEGEND_GAP_MM)
    if letter:
        subfig.text(0.005, 0.995, letter, weight="bold", size=PANEL_LABEL_SIZE_PT, va="top")


def _figure_name(name: str, ramp: str) -> str:
    if ramp not in RAMP_SUFFIXES:
        raise ValueError(f"unknown ramp drawing {ramp!r}; expected one of {sorted(RAMP_SUFFIXES)}")
    return f"{name}{RAMP_SUFFIXES[ramp]}"


def write_study_design(out_dir: Path = PAPER_ROOT, runs_root: Path = RUNS_ROOT,
                       ramp: str = LINEAR_RAMP) -> tuple[Path, Path]:
    """Figure → `<out_dir>/study_design.{pdf,png}` (Ramp row watt-linear, GET as a dot on the line);
    `ramp="straight"` → `study_design_v1`, `ramp="bent"` → `study_design_v2` (piecewise-scale ramp)."""
    name = _figure_name(FIGURE_NAME, ramp)
    characteristics = read_characteristics()
    work_rates = example_work_rates(runs_root=runs_root)
    size = (mm_to_inch(DOUBLE_COLUMN_MM), mm_to_inch(PANEL_A_HEIGHT_MM + PANEL_B_HEIGHT_MM))
    with plt.rc_context(RC_PARAMS):
        fig = plt.figure(figsize=size)
        panel_a, panel_b = fig.subfigures(2, 1, height_ratios=(PANEL_A_HEIGHT_MM, PANEL_B_HEIGHT_MM))
        _draw_panel_a(panel_a, work_rates, characteristics, read_get_power(), ramp=ramp)
        _draw_panel_b(panel_b)
        paths = save(fig, name, out_dir)
        plt.close(fig)
    return paths


def write_study_design_profiles(out_dir: Path = PAPER_ROOT, runs_root: Path = RUNS_ROOT,
                                ramp: str = LINEAR_RAMP) -> tuple[Path, Path]:
    """Panel A alone (work-rate profiles), no panel letter → `<out_dir>/study_design_profiles.{pdf,png}`;
    `ramp="straight"` / `"bent"` → `study_design_profiles_v1` / `_v2`."""
    name = _figure_name(PROFILES_FIGURE_NAME, ramp)
    characteristics = read_characteristics()
    work_rates = example_work_rates(runs_root=runs_root)
    with plt.rc_context(RC_PARAMS):
        fig = plt.figure(figsize=(mm_to_inch(DOUBLE_COLUMN_MM), mm_to_inch(PANEL_A_HEIGHT_MM)))
        _draw_panel_a(fig.subfigures(1, 1), work_rates, characteristics, read_get_power(), letter=None,
                      ramp=ramp)
        paths = save(fig, name, out_dir)
        plt.close(fig)
    return paths


def write_study_design_structure(out_dir: Path = PAPER_ROOT) -> tuple[Path, Path]:
    """Panel B alone (training and test data per analysis), no panel letter →
    `<out_dir>/study_design_structure.{pdf,png}`."""
    with plt.rc_context(RC_PARAMS):
        fig = plt.figure(figsize=(mm_to_inch(DOUBLE_COLUMN_MM), mm_to_inch(PANEL_B_HEIGHT_MM)))
        _draw_panel_b(fig.subfigures(1, 1), letter=None)
        paths = save(fig, STRUCTURE_FIGURE_NAME, out_dir)
        plt.close(fig)
    return paths
