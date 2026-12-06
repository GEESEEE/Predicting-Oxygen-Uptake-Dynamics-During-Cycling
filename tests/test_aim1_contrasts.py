"""Aim 1 paired contrasts: the Holm step, the paired join by participant ID and the three
families. Synthetic visit metrics only."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pipeline.aim1_contrasts import (NO_WR_REFERENCE, PRIMARY_FAMILY, WR_REFERENCE, IncompleteMetricsError,
                                     MissingConfigurationError, ParticipantMismatchError,
                                     aim1_contrasts, holm, paired_differences, registered_participants,
                                     vs_family_name)
from pipeline.evaluate import SUMMARY_NAME, VISIT_METRICS_SEEDAVG_COLUMNS, VISIT_METRICS_SEEDAVG_NAME
from pipeline.runs import A1_POOLED, PARTICIPANTS, Run

POOLED_PARTICIPANTS = 27  # n = 27, df = 26
CONFIGURATIONS = (WR_REFERENCE, "WR+VENT", NO_WR_REFERENCE, "HR")
RUN = Run("synthetic_contrasts", ("Lucas",), CONFIGURATIONS)
PROTOCOLS = ("PRBS", "Step")
CONFIG_OFFSETS = {WR_REFERENCE: 0.0, "WR+VENT": 10.0, NO_WR_REFERENCE: 150.0, "HR": 300.0}
BASE_RMSE, NOISE_SD = 200.0, 20.0


def _visit_rows(seed: int = 0) -> pd.DataFrame:
    """Two visits per Lucas participant x configuration, rows shuffled."""
    rng = np.random.default_rng(seed)
    rows = [(c, p, "Lucas", pr, f"{p}_{pr}", 100, BASE_RMSE + CONFIG_OFFSETS[c] + rng.normal(0.0, NOISE_SD), 0.0, 0.0)
            for c in CONFIGURATIONS for p in PARTICIPANTS["Lucas"] for pr in PROTOCOLS]
    frame = pd.DataFrame(rows, columns=VISIT_METRICS_SEEDAVG_COLUMNS)
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _write(root: Path, frame: pd.DataFrame) -> None:
    folder = root / RUN.run_id / SUMMARY_NAME
    folder.mkdir(parents=True)
    frame.to_csv(folder / VISIT_METRICS_SEEDAVG_NAME, index=False)


def _participant_means(frame: pd.DataFrame, config_id: str) -> np.ndarray:
    """Participant mean RMSE in registry order, computed independently of the module."""
    rows = frame[frame["config_id"] == config_id]
    return np.array([rows.loc[rows["participant_id"] == p, "rmse"].mean() for p in sorted(PARTICIPANTS["Lucas"])])


# --- Holm -------------------------------------------------------------------------------------------------------

def test_holm_on_a_known_example() -> None:
    # sorted 0.01, 0.03, 0.04 → 3 x 0.01, 2 x 0.03, max(1 x 0.04, 0.06); back in input order
    np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


def test_holm_caps_at_one() -> None:
    np.testing.assert_allclose(holm(np.array([0.6, 0.9])), [1.0, 1.0])


# --- paired join ------------------------------------------------------------------------------------------------

def test_paired_differences_match_participants_by_id_not_row_order() -> None:
    expected = frozenset({"P1", "P2", "P3"})
    config = pd.Series([130.0, 110.0, 120.0], index=pd.Index(["P3", "P1", "P2"], name="participant_id"))
    reference = pd.Series([100.0, 105.0, 101.0], index=pd.Index(["P2", "P3", "P1"], name="participant_id"))
    d = paired_differences(config, reference, expected, "test")
    assert list(d.index) == ["P1", "P2", "P3"]
    np.testing.assert_allclose(d.to_numpy(), [110.0 - 101.0, 120.0 - 100.0, 130.0 - 105.0])


def test_paired_differences_reject_a_missing_participant() -> None:
    expected = frozenset({"P1", "P2", "P3"})
    config = pd.Series([1.0, 2.0, 3.0], index=["P1", "P2", "P3"])
    with pytest.raises(ParticipantMismatchError, match=r"missing \['P3'\]"):
        paired_differences(config, config.drop("P3"), expected, "test")


def test_paired_differences_reject_an_unexpected_participant() -> None:
    expected = frozenset({"P1", "P2"})
    config = pd.Series([1.0, 2.0, 3.0], index=["P1", "P2", "X9"])
    with pytest.raises(ParticipantMismatchError, match=r"unexpected \['X9'\]"):
        paired_differences(config, config.drop("X9"), expected, "test")


def test_pooled_run_expects_the_27_registered_participants() -> None:
    assert len(registered_participants(A1_POOLED)) == POOLED_PARTICIPANTS


def test_contrasts_raise_when_a_registered_participant_is_absent(tmp_path: Path) -> None:
    # absent from every configuration, so the visit sets still agree and only the participant check catches it
    frame = _visit_rows()
    _write(tmp_path, frame[frame["participant_id"] != "L05"])
    with pytest.raises(ParticipantMismatchError, match=r"missing \['L05'\]"):
        aim1_contrasts(RUN, runs_root=tmp_path)


# --- families ---------------------------------------------------------------------------------------------------

def test_contrasts_from_shuffled_rows_match_a_paired_t_test(tmp_path: Path) -> None:
    frame = _visit_rows()
    _write(tmp_path, frame)
    table = aim1_contrasts(RUN, runs_root=tmp_path)
    row = table[(table["family"] == PRIMARY_FAMILY) & (table["config_id"] == "WR+VENT")].iloc[0]
    config, reference = _participant_means(frame, "WR+VENT"), _participant_means(frame, WR_REFERENCE)
    expected = stats.ttest_rel(config, reference)
    ci = expected.confidence_interval(0.95)
    n = len(registered_participants(RUN))
    assert (row["reference"], row["n_participants"], row["df"]) == (WR_REFERENCE, n, n - 1)
    assert row["diff_mean"] == pytest.approx((config - reference).mean())
    assert (row["t"], row["p_raw"]) == (pytest.approx(expected.statistic), pytest.approx(expected.pvalue))
    assert (row["diff_ci_lo"], row["diff_ci_hi"]) == (pytest.approx(ci.low), pytest.approx(ci.high))


def test_each_family_is_holm_adjusted_on_its_own(tmp_path: Path) -> None:
    _write(tmp_path, _visit_rows())
    table = aim1_contrasts(RUN, runs_root=tmp_path)
    sizes = table.groupby("family").size().to_dict()
    others = len(CONFIGURATIONS) - 1
    assert sizes == {PRIMARY_FAMILY: 2, vs_family_name(WR_REFERENCE): others, vs_family_name(NO_WR_REFERENCE): others}
    for _, family in table.groupby("family"):
        np.testing.assert_allclose(family["p_holm"], holm(family["p_raw"].to_numpy()))
    by_key = table.set_index(["family", "config_id"])
    primary = by_key.loc[(PRIMARY_FAMILY, NO_WR_REFERENCE)]
    reversed_sign = by_key.loc[(vs_family_name(NO_WR_REFERENCE), WR_REFERENCE)]
    assert reversed_sign["t"] == pytest.approx(-primary["t"])
    assert reversed_sign["p_raw"] == pytest.approx(primary["p_raw"])
    assert by_key.loc[(vs_family_name(WR_REFERENCE), "WR+VENT"), "p_raw"] == pytest.approx(
        by_key.loc[(PRIMARY_FAMILY, "WR+VENT"), "p_raw"])


# --- input guards -----------------------------------------------------------------------------------------------

def test_paired_differences_reject_a_duplicated_participant() -> None:
    expected = frozenset({"P1", "P2"})
    config = pd.Series([1.0, 2.0], index=["P1", "P2"])
    duplicated = pd.Series([1.0, 2.0, 3.0], index=["P1", "P2", "P2"])
    with pytest.raises(ParticipantMismatchError, match=r"duplicated \['P2'\]"):
        paired_differences(config, duplicated, expected, "test")


def test_contrasts_raise_on_a_non_finite_visit_rmse(tmp_path: Path) -> None:
    frame = _visit_rows()
    hit = (frame["config_id"] == "HR") & (frame["participant_id"] == "L05") & (frame["protocol"] == "Step")
    _write(tmp_path, frame.assign(rmse=frame["rmse"].mask(hit)))
    with pytest.raises(IncompleteMetricsError, match="non-finite"):
        aim1_contrasts(RUN, runs_root=tmp_path)


def test_contrasts_raise_when_configurations_cover_different_visits(tmp_path: Path) -> None:
    frame = _visit_rows()
    # L05 keeps a PRBS visit for HR, so the participant check alone would pass; the visit sets differ
    hit = (frame["config_id"] == "HR") & (frame["participant_id"] == "L05") & (frame["protocol"] == "Step")
    _write(tmp_path, frame[~hit])
    with pytest.raises(IncompleteMetricsError, match="different visits"):
        aim1_contrasts(RUN, runs_root=tmp_path)


def test_contrasts_raise_when_a_named_configuration_is_missing(tmp_path: Path) -> None:
    frame = _visit_rows()
    _write(tmp_path, frame[frame["config_id"] != NO_WR_REFERENCE])
    run = Run(RUN.run_id, RUN.cohorts, tuple(c for c in CONFIGURATIONS if c != NO_WR_REFERENCE))
    with pytest.raises(MissingConfigurationError, match=NO_WR_REFERENCE.replace("+", r"\+")):
        aim1_contrasts(run, runs_root=tmp_path)
