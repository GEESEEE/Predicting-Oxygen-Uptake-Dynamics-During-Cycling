"""Aim 2 paired tests: per left-out condition (2c: direction) x configuration,
a two-sided paired t-test on the per-participant difference d = RMSE(unseen) − RMSE(seen) in mL/min (the Aim 2
outcome); mean d with a 95 % t-CI (not adjusted for multiplicity); and the Holm-adjusted p within each analysis.

Input: `outputs/aim2/participants.csv` (`pipeline.aim2_outcome`). Tested rows: 2a/2b on the left-out condition's
visits (scope = the condition), 2c on all of the test cohort's visits (scope `all`); the 2c per-protocol scopes stay
descriptive. Every comparison the registry defines (arms and transfers x their configurations) must be in the file
with exactly its registered test participants, once each, and finite differences, else a `ContrastInputError`: an
interim or partial file would otherwise change the Holm denominator or the pairing.

Families, each Holm-adjusted on its own: `2a` (3 levels x 3 configurations = 9), `2b` (4 protocols x 3 = 12),
`2c` (2 directions x 3 = 6). File: `outputs/paper/aim2_contrasts.csv`, one row per comparison
(`AIM2_CONTRAST_COLUMNS`).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from pipeline.aim1_contrasts import CI_LEVEL, CONTRASTS_ROOT, ContrastInputError, holm
from pipeline.aim2_outcome import ALL_PROTOCOLS, OUTCOME_ROOT, PARTICIPANTS_NAME
from pipeline.runs import A2A_ARMS, A2B_ARMS, A2C_STUDY, A2C_TRANSFERS, CohortTransfer, LeftOutArm

logger = logging.getLogger(__name__)

AIM2_CONTRASTS_NAME = "aim2_contrasts.csv"
COMPARISON_KEYS = ["family", "condition", "config_id"]
AIM2_CONTRAST_COLUMNS = [*COMPARISON_KEYS, "n_participants", "diff_mean", "diff_ci_lo", "diff_ci_hi", "t", "df",
                         "p_raw", "p_holm"]

Comparison = tuple[str, str, str]  # (family, condition, config_id)


class ComparisonMismatchError(ContrastInputError):
    """The outcome file does not hold exactly the registry's comparisons, or a comparison's participants differ."""


class NonFiniteDifferenceError(ContrastInputError):
    """A participant difference is not finite."""


def transfer_condition(spec: CohortTransfer) -> str:
    """The `condition` label `aim2_outcome` gives a transfer, e.g. `Gies_to_Lucas`."""
    return f"{spec.train_cohort}_to_{spec.test_cohort}"


def expected_comparisons(arms: tuple[LeftOutArm, ...] = A2A_ARMS + A2B_ARMS,
                         transfers: tuple[CohortTransfer, ...] = A2C_TRANSFERS) -> dict[Comparison, frozenset[str]]:
    """Every tested comparison with its registered test participants (seen and unseen arms share both)."""
    left_out = {(arm.study, arm.left_out, c): frozenset(arm.run.fold_ids)
                for arm in arms for c in arm.run.configurations}
    transferred = {(A2C_STUDY, transfer_condition(spec), c): frozenset(spec.run.fold_ids)
                   for spec in transfers for c in spec.run.configurations}
    return {**left_out, **transferred}


def tested_rows(participants: pd.DataFrame) -> pd.DataFrame:
    """The main-comparison rows (2a/2b: scope = condition; 2c: scope `all`), with `study` renamed to `family`."""
    is_transfer = participants["study"] == A2C_STUDY
    is_tested = np.where(is_transfer, participants["scope"] == ALL_PROTOCOLS,
                         participants["scope"] == participants["condition"])
    return participants.loc[is_tested].rename(columns={"study": "family"})


def _check_comparisons(tested: pd.DataFrame, expected: dict[Comparison, frozenset[str]]) -> None:
    found = {key: ids for key, ids in tested.groupby(COMPARISON_KEYS, sort=False)["participant_id"]}
    missing, unexpected = sorted(set(expected) - set(found)), sorted(set(found) - set(expected))
    if missing or unexpected:
        raise ComparisonMismatchError(f"comparisons missing from the outcome file: {missing}; not in the registry: "
                                      f"{unexpected}")
    for key, ids in found.items():
        if ids.duplicated().any() or set(ids) != expected[key]:
            raise ComparisonMismatchError(f"{key}: {len(ids)} participant rows, expected {len(expected[key])} "
                                          f"distinct; missing {sorted(expected[key] - set(ids))}, unexpected "
                                          f"{sorted(set(ids) - expected[key])}, duplicated "
                                          f"{sorted(set(ids[ids.duplicated()]))}")
    non_finite = tested.loc[~np.isfinite(tested["diff"].to_numpy(dtype=np.float64)), COMPARISON_KEYS]
    if len(non_finite):
        raise NonFiniteDifferenceError(f"{len(non_finite)} non-finite differences, e.g. "
                                       f"{non_finite.head(3).to_dict('records')}")


def comparison_row(diffs: np.ndarray) -> dict:
    """Paired t-test as the one-sample t-test of d against 0 (what `ttest_rel(unseen, seen)` computes)."""
    result = stats.ttest_1samp(diffs, 0.0)
    ci = result.confidence_interval(confidence_level=CI_LEVEL)
    return {"n_participants": len(diffs), "diff_mean": diffs.mean(), "diff_ci_lo": ci.low, "diff_ci_hi": ci.high,
            "t": result.statistic, "df": result.df, "p_raw": result.pvalue}


def contrast_table(participants: pd.DataFrame, expected: dict[Comparison, frozenset[str]]) -> pd.DataFrame:
    """One row per comparison, in file order; Holm within each family."""
    tested = tested_rows(participants)
    _check_comparisons(tested, expected)
    rows = pd.DataFrame([{**dict(zip(COMPARISON_KEYS, key)), **comparison_row(group["diff"].to_numpy(np.float64))}
                         for key, group in tested.groupby(COMPARISON_KEYS, sort=False)])
    p_holm = rows.groupby("family", sort=False)["p_raw"].transform(lambda p: holm(p.to_numpy()))
    return rows.assign(p_holm=p_holm)[AIM2_CONTRAST_COLUMNS]


def write_aim2_contrasts(outcome_dir: Path = OUTCOME_ROOT, out_dir: Path = CONTRASTS_ROOT) -> Path:
    """`<outcome_dir>/participants.csv` → `<out_dir>/aim2_contrasts.csv`; returns its path."""
    table = contrast_table(pd.read_csv(outcome_dir / PARTICIPANTS_NAME), expected_comparisons())
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / AIM2_CONTRASTS_NAME
    table.to_csv(path, index=False)
    logger.info("Aim 2 contrasts: %d comparisons in %d families written to %s", len(table),
                table["family"].nunique(), path)
    return path
