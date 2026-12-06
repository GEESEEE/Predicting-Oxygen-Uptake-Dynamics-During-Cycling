"""Aim 2 paired tests: the tested rows, the per-family Holm step and the registry checks.
Synthetic participant rows in the `aim2_outcome` layout, over the real Aim 2 registry."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pipeline.aim1_contrasts import holm
from pipeline.aim2_contrasts import (AIM2_CONTRAST_COLUMNS, AIM2_CONTRASTS_NAME, ComparisonMismatchError,
                                     NonFiniteDifferenceError, contrast_table, expected_comparisons,
                                     write_aim2_contrasts)
from pipeline.aim2_outcome import ALL_PROTOCOLS, PARTICIPANT_COLUMNS, PARTICIPANTS_NAME, summary_rows
from pipeline.runs import A2C_STUDY

FAMILY_SIZES = {"2a": 9, "2b": 12, "2c": 6}  # Aim 2 families
DESCRIPTIVE_SCOPE = "Ramp"  # a 2c per-protocol scope: in the outcome file, never tested
BASE_RMSE, LOSS, NOISE_SD = 200.0, 15.0, 25.0


def _participant_rows(seed: int = 0) -> pd.DataFrame:
    """One row per registered comparison x test participant, plus a descriptive 2c scope, rows shuffled."""
    rng = np.random.default_rng(seed)
    rows = []
    for (family, condition, config_id), ids in expected_comparisons().items():
        scopes = (ALL_PROTOCOLS, DESCRIPTIVE_SCOPE) if family == A2C_STUDY else (condition,)
        for scope in scopes:
            for participant_id in sorted(ids):
                seen = BASE_RMSE + rng.normal(0.0, NOISE_SD)
                unseen = seen + LOSS + rng.normal(0.0, NOISE_SD)
                rows.append((family, condition, scope, config_id, participant_id, 1, seen, unseen, unseen - seen))
    frame = pd.DataFrame(rows, columns=PARTICIPANT_COLUMNS)
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def test_one_row_per_registered_comparison_and_holm_within_each_family() -> None:
    table = contrast_table(_participant_rows(), expected_comparisons())
    assert table["family"].value_counts().to_dict() == FAMILY_SIZES
    for _, family in table.groupby("family"):
        np.testing.assert_allclose(family["p_holm"], holm(family["p_raw"].to_numpy()))


def test_matches_the_paired_t_test_and_the_outcome_summary() -> None:
    participants = _participant_rows()
    table = contrast_table(participants, expected_comparisons()).set_index(["family", "condition", "config_id"])
    summary = summary_rows(participants).rename(columns={"study": "family"})
    tested = summary[(summary["scope"] == summary["condition"]) | (summary["scope"] == ALL_PROTOCOLS)]
    for row in tested.itertuples():
        key = (row.family, row.condition, row.config_id)
        rows = participants[(participants["study"] == row.family) & (participants["condition"] == row.condition)
                            & (participants["scope"] == row.scope) & (participants["config_id"] == row.config_id)]
        assert table.loc[key, "p_raw"] == pytest.approx(stats.ttest_rel(rows["rmse_unseen"], rows["rmse_seen"]).pvalue)
        assert table.loc[key, ["diff_mean", "diff_ci_lo", "diff_ci_hi"]].to_numpy() == pytest.approx(
            [row.diff_mean, row.diff_ci_lo, row.diff_ci_hi])
    assert len(table) == len(tested) == sum(FAMILY_SIZES.values())  # the 2c per-protocol scopes are not tested


def test_a_missing_comparison_is_rejected() -> None:
    participants = _participant_rows()
    partial = participants[participants["condition"] != "Step"]
    with pytest.raises(ComparisonMismatchError, match="missing from the outcome file"):
        contrast_table(partial, expected_comparisons())


def test_a_duplicated_participant_is_rejected() -> None:
    participants = _participant_rows()
    tested_row = participants[(participants["study"] == "2b") & (participants["scope"] == "PRBS")].head(1)
    with pytest.raises(ComparisonMismatchError, match=r"duplicated \['L\d+'\]"):
        contrast_table(pd.concat([participants, tested_row], ignore_index=True), expected_comparisons())


def test_a_missing_participant_is_rejected() -> None:
    participants = _participant_rows()
    is_dropped = ((participants["study"] == "2a") & (participants["scope"] == "Medium")
                  & (participants["participant_id"] == "G08"))
    with pytest.raises(ComparisonMismatchError, match=r"missing \['G08'\]"):
        contrast_table(participants[~is_dropped], expected_comparisons())


def test_a_non_finite_difference_is_rejected() -> None:
    participants = _participant_rows()
    first_tested = participants.index[participants["scope"] == participants["condition"]][0]
    with pytest.raises(NonFiniteDifferenceError):
        contrast_table(participants.assign(diff=participants["diff"].where(participants.index != first_tested)),
                       expected_comparisons())


def test_write_reads_the_outcome_file(tmp_path: Path) -> None:
    _participant_rows().to_csv(tmp_path / PARTICIPANTS_NAME, index=False)
    path = write_aim2_contrasts(outcome_dir=tmp_path, out_dir=tmp_path / "paper")
    assert path == tmp_path / "paper" / AIM2_CONTRASTS_NAME
    assert list(pd.read_csv(path).columns) == AIM2_CONTRAST_COLUMNS
