"""Display code of Table 2 and the Table S8 contrast columns: number formats, the reference-row dash and
the NaN guard. Synthetic values only."""
from __future__ import annotations

import math
from collections.abc import Callable

import pandas as pd
import pytest

from figures import aim1_key_configurations as table2
from figures import table_s8_contrasts as s8
from figures.aim1_dot_plot import REFERENCE_CONFIG, WITHIN_COHORT_RUN_IDS
from pipeline.aim1_contrasts import NO_WR_REFERENCE, WR_REFERENCE

POOLED_N, COHORT_N = 27, 14
FAMILY_SIZE = 45


def test_format_diff_ci_signs_both_bounds_with_a_true_minus() -> None:
    assert table2.format_diff_ci(9.9, -1.4, 18.8) == "+10 [−1, +19]"


def test_format_p_floors_at_one_in_a_thousand() -> None:
    assert (table2.format_p(0.0004), table2.format_p(0.03106)) == ("< 0.001", "0.031")


@pytest.mark.parametrize("call", [lambda: table2.format_diff_ci(math.nan, 0.0, 1.0),
                                  lambda: table2.format_diff_ci(1.0, math.nan, 1.0),
                                  lambda: table2.format_p(math.nan)])
def test_formatters_raise_on_nan_instead_of_printing_a_dash(call: Callable[[], str]) -> None:
    with pytest.raises(table2.MissingContrastError):
        call()


def _table2_values(contrast_nan_for: str | None = None) -> pd.DataFrame:
    """Every column `format_table` reads; contrasts NaN for WR (as the reindex leaves it) and `contrast_nan_for`."""
    rows = {}
    for config in table2.KEY_CONFIGURATIONS:
        is_nan = config in (REFERENCE_CONFIG, contrast_nan_for)
        row = {"n_participants": POOLED_N, "rmse_mean": 200.0, "rmse_sd_participants": 30.0, "bias_mean": -1.0,
               "bias_sd_participants": 110.0, "r_rm_mean": 0.957, "ba_loa_lo_mean": -389.0, "ba_loa_hi_mean": 366.0,
               "vo2peak_diff_mean": 216.0, "vo2peak_diff_sd_participants": 263.0,
               **{c: (math.nan if is_nan else v) for c, v in
                  {"diff_mean": 10.0, "diff_ci_lo": 1.0, "diff_ci_hi": 19.0, "p_raw": 0.03, "p_holm": 0.03}.items()}}
        for cohort in WITHIN_COHORT_RUN_IDS:
            row |= {f"rmse_mean_{cohort.lower()}": 194.0, f"rmse_sd_participants_{cohort.lower()}": 36.0,
                    f"n_participants_{cohort.lower()}": COHORT_N}
        rows[config] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def test_table2_shows_a_dash_only_for_the_reference_row() -> None:
    lines = table2.format_table(_table2_values()).splitlines()
    wr_row = next(line for line in lines if line.startswith(f"| `{REFERENCE_CONFIG}` |"))
    assert wr_row.count(table2.EMPTY) == 2
    assert "+10 [+1, +19] | 0.030" in next(line for line in lines if line.startswith("| `WR+VENT` |"))


def test_table2_raises_when_a_non_reference_contrast_is_nan() -> None:
    with pytest.raises(table2.MissingContrastError):
        table2.format_table(_table2_values(contrast_nan_for="WR+VENT"))


def test_table2_headers_and_legend() -> None:
    text = table2.format_table(_table2_values())
    assert f"(n = {COHORT_N})" in text
    assert "pre-specified" not in text
    assert f"over the {len(table2.PRIMARY_CONFIGURATIONS)} primary contrasts" in text


def _s8_values() -> pd.DataFrame:
    configs = (WR_REFERENCE, "WR+VENT", NO_WR_REFERENCE)
    rows = {}
    for config in configs:
        row = {"n_participants": POOLED_N, "rmse_mean": 200.0}
        for ref in s8.REFERENCES:
            is_ref = config == ref
            row |= {f"{c}_vs_{ref}": (math.nan if is_ref else v) for c, v in
                    {"diff_mean": 10.0, "diff_ci_lo": 1.0, "diff_ci_hi": 19.0, "p_raw": 0.03, "p_holm": 0.03}.items()}
            row[f"n_contrasts_vs_{ref}"] = math.nan if is_ref else FAMILY_SIZE
        rows[config] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def test_s8_dashes_each_reference_against_itself_and_states_the_family_size() -> None:
    text = s8.format_table(_s8_values())
    lines = text.splitlines()
    for ref, column in zip(s8.REFERENCES, (1, 3)):
        cells = [c.strip() for c in next(line for line in lines if line.startswith(f"| `{ref}` |")).split("|")[1:-1]]
        assert cells[column:column + 2] == [table2.EMPTY, table2.EMPTY]
    assert f"({FAMILY_SIZE} contrasts per reference)" in text


def test_s8_rejects_a_family_that_does_not_cover_summary() -> None:
    family = pd.DataFrame({"config_id": ["WR+VENT"]})
    with pytest.raises(s8.ConfigurationSetMismatchError, match="only in summary.csv"):
        s8._check_family_covers_summary(pd.Index([WR_REFERENCE, "WR+VENT", "HR"]), family, WR_REFERENCE)
