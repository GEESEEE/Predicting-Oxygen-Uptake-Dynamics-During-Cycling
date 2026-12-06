"""Aim 1 paired contrasts: per participant, d = RMSE(configuration) −
RMSE(reference) in mL/min; a two-sided paired t-test on d; mean d with a 95 % t-CI (not adjusted for multiplicity);
and the Holm-adjusted p within each family.

Input: `A1_pooled`, group `all`. Participant value = the mean of its visit values in
`summary/visit_metrics_seedavg.csv` (seed-averaged RMSE; the values behind `summary.csv`'s
`rmse_mean`). Participants are paired by ID, never by row order; both sides of every contrast must hold exactly the
run's registered participants (`pipeline.runs.PARTICIPANTS`, 27 for `A1_pooled`), every configuration needs a finite
RMSE on the same visits, and every configuration a family names must be in the file, else it raises a
`ContrastInputError`.

Families, each Holm-adjusted on its own (a contrast in two families gets a different adjusted p in each):
- `primary`: `WR+VENT` and `HR+VENT+TSI+ANTHRO` vs `WR` (Holm over 2; main text);
- `vs_WR`: every other configuration vs `WR` (Holm over 45; supplement);
- `vs_HR+VENT+TSI+ANTHRO`: every other configuration vs `HR+VENT+TSI+ANTHRO` (Holm over 45; supplement).

File: `outputs/paper/aim1_contrasts.csv`, one row per family x configuration (`CONTRAST_COLUMNS`).
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from pipeline.evaluate import SUMMARY_NAME, VISIT_METRICS_SEEDAVG_NAME
from pipeline.provenance import REPO_ROOT
from pipeline.runs import A1_POOLED, PARTICIPANTS, Run
from pipeline.train import RUNS_ROOT

logger = logging.getLogger(__name__)

CONTRASTS_ROOT = REPO_ROOT / "outputs" / "paper"  # = figures.style.PAPER_ROOT (pipeline/ does not import figures/)
CONTRASTS_NAME = "aim1_contrasts.csv"
WR_REFERENCE = "WR"
NO_WR_REFERENCE = "HR+VENT+TSI+ANTHRO"
PRIMARY_CONFIGURATIONS = ("WR+VENT", NO_WR_REFERENCE)  # the two Aim 2 carry-forward configurations besides WR
PRIMARY_FAMILY = "primary"
CI_LEVEL = 0.95
HOLM_METHOD = "holm"
CONTRAST_COLUMNS = ["family", "config_id", "reference", "n_participants", "diff_mean", "diff_ci_lo", "diff_ci_hi",
                    "t", "df", "p_raw", "p_holm"]


class ContrastInputError(ValueError):
    """The visit metrics cannot give valid paired contrasts."""


class ParticipantMismatchError(ContrastInputError):
    """A configuration or its reference does not hold exactly the run's registered participants."""


class IncompleteMetricsError(ContrastInputError):
    """A visit RMSE is not finite, or the configurations were not evaluated on the same visits."""


class MissingConfigurationError(ContrastInputError):
    """A configuration or reference that a family names is not in the visit metrics."""


@dataclass(frozen=True)
class Family:
    name: str
    reference: str
    configurations: tuple[str, ...]


def vs_family_name(reference: str) -> str:
    return f"vs_{reference}"


def families(configurations: tuple[str, ...]) -> tuple[Family, ...]:
    """The three families over the run's configurations: primary, all others vs WR, all others vs the no-WR one."""
    def others(reference: str) -> tuple[str, ...]:
        return tuple(c for c in configurations if c != reference)

    return (Family(PRIMARY_FAMILY, WR_REFERENCE, PRIMARY_CONFIGURATIONS),
            Family(vs_family_name(WR_REFERENCE), WR_REFERENCE, others(WR_REFERENCE)),
            Family(vs_family_name(NO_WR_REFERENCE), NO_WR_REFERENCE, others(NO_WR_REFERENCE)))


def _check_visits(visits: pd.DataFrame) -> None:
    """A NaN visit would be skipped by the mean, so d would compare different visit sets; raise instead."""
    non_finite = visits.loc[~np.isfinite(visits["rmse"].to_numpy(dtype=np.float64)), ["config_id", "visit_id"]]
    if len(non_finite):
        raise IncompleteMetricsError(f"{len(non_finite)} visit rows with a non-finite RMSE, e.g. "
                                     f"{non_finite.head(3).to_dict('records')}")
    visit_sets = {c: frozenset(ids) for c, ids in visits.groupby("config_id")["visit_id"]}
    if len(set(visit_sets.values())) > 1:
        common = Counter(visit_sets.values()).most_common(1)[0][0]
        differing = {c: sorted(s ^ common)[:3] for c, s in visit_sets.items() if s != common}
        raise IncompleteMetricsError(f"configurations evaluated on different visits (config: first visits that "
                                     f"differ from the most common set of {len(common)}): {differing}")


def participant_rmse(visits: pd.DataFrame) -> pd.Series:
    """Seed-averaged participant RMSE (mean over its visits), indexed by (config_id, participant_id)."""
    _check_visits(visits)
    return visits.groupby(["config_id", "participant_id"])["rmse"].mean()


def read_participant_rmse(run_id: str = A1_POOLED.run_id, runs_root: Path = RUNS_ROOT) -> pd.Series:
    return participant_rmse(pd.read_csv(runs_root / run_id / SUMMARY_NAME / VISIT_METRICS_SEEDAVG_NAME))


def registered_participants(run: Run) -> frozenset[str]:
    """The participant IDs of the run's cohorts (27 for `A1_pooled`)."""
    return frozenset(p for cohort in run.cohorts for p in PARTICIPANTS[cohort])


def _check_participants(ids: pd.Index, expected: frozenset[str], label: str) -> None:
    if ids.has_duplicates or set(ids) != expected:
        missing, unexpected = sorted(expected - set(ids)), sorted(set(ids) - expected)
        duplicated = sorted(set(ids[ids.duplicated()]))
        raise ParticipantMismatchError(f"{label}: {len(ids)} participants, expected {len(expected)}; missing "
                                       f"{missing}, unexpected {unexpected}, duplicated {duplicated}")


def paired_differences(config_rmse: pd.Series, reference_rmse: pd.Series, expected: frozenset[str],
                       label: str) -> pd.Series:
    """d = configuration − reference per participant (indexed by participant_id), matched by ID, sorted by ID."""
    _check_participants(config_rmse.index, expected, label)
    _check_participants(reference_rmse.index, expected, f"{label} (reference)")
    order = sorted(expected)
    return config_rmse.loc[order] - reference_rmse.loc[order]


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values, in the input order."""
    return multipletests(np.asarray(p_values, dtype=np.float64), method=HOLM_METHOD)[1]


def contrast_row(config_id: str, reference: str, rmse: pd.Series, expected: frozenset[str]) -> dict:
    """Paired t-test of one configuration against a reference (the one-sample t-test on d, as `ttest_rel` does)."""
    d = paired_differences(rmse.xs(config_id, level="config_id"), rmse.xs(reference, level="config_id"), expected,
                           f"{config_id} − {reference}")
    result = stats.ttest_1samp(d.to_numpy(), 0.0)
    ci = result.confidence_interval(confidence_level=CI_LEVEL)
    return {"config_id": config_id, "reference": reference, "n_participants": len(d), "diff_mean": d.mean(),
            "diff_ci_lo": ci.low, "diff_ci_hi": ci.high, "t": result.statistic, "df": result.df,
            "p_raw": result.pvalue}


def family_table(family: Family, rmse: pd.Series, expected: frozenset[str]) -> pd.DataFrame:
    rows = pd.DataFrame([contrast_row(c, family.reference, rmse, expected) for c in family.configurations])
    return rows.assign(family=family.name, p_holm=holm(rows["p_raw"].to_numpy()))[CONTRAST_COLUMNS]


def _check_configurations(rmse: pd.Series, family_list: tuple[Family, ...]) -> None:
    named = {c for f in family_list for c in (f.reference, *f.configurations)}
    missing = sorted(named - set(rmse.index.get_level_values("config_id")))
    if missing:
        raise MissingConfigurationError(f"configurations named by the contrast families but not in the visit "
                                        f"metrics: {missing}")


def contrast_table(rmse: pd.Series, expected: frozenset[str], configurations: tuple[str, ...]) -> pd.DataFrame:
    """All three families, one row per family x configuration."""
    family_list = families(configurations)
    _check_configurations(rmse, family_list)
    tables = [family_table(f, rmse, expected) for f in family_list]
    return pd.concat(tables, ignore_index=True)


def aim1_contrasts(run: Run = A1_POOLED, runs_root: Path = RUNS_ROOT) -> pd.DataFrame:
    """The contrast table of `run` (default `A1_pooled`) from its `visit_metrics_seedavg.csv`."""
    rmse = read_participant_rmse(run.run_id, runs_root)
    return contrast_table(rmse, registered_participants(run), run.configurations)


def write_aim1_contrasts(out_dir: Path = CONTRASTS_ROOT, runs_root: Path = RUNS_ROOT) -> Path:
    """`A1_pooled` contrasts → `<out_dir>/aim1_contrasts.csv`; returns its path."""
    table = aim1_contrasts(runs_root=runs_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / CONTRASTS_NAME
    table.to_csv(path, index=False)
    logger.info("Aim 1 contrasts: %d rows in %d families written to %s", len(table), table["family"].nunique(), path)
    return path
