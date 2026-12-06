"""Table S8's contrast columns: per Aim 1 configuration, Δ vs `WR` [95 % CI] with its Holm p (family
`vs_WR`, Holm over 45) and Δ vs `HR+VENT+TSI+ANTHRO` [95 % CI] with its Holm p (family `vs_HR+VENT+TSI+ANTHRO`,
Holm over 45). Values from `pipeline.aim1_contrasts`; a reference against itself shows a dash. Rows are ordered by
pooled RMSE, as in Table S8 (`A1_pooled/summary/summary.csv`, group `all`).

Files in `outputs/paper/`: `table_s8_contrasts.csv` (unrounded) and `table_s8_contrasts.md`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from figures.aim1_dot_plot import read_summary
from figures.aim1_key_configurations import EMPTY, format_diff_ci, format_p
from figures.style import PAPER_ROOT
from pipeline.aim1_contrasts import NO_WR_REFERENCE, WR_REFERENCE, aim1_contrasts, vs_family_name
from pipeline.runs import A1_POOLED
from pipeline.train import RUNS_ROOT

VALUES_NAME, TABLE_NAME = "table_s8_contrasts.csv", "table_s8_contrasts.md"
REFERENCES = (WR_REFERENCE, NO_WR_REFERENCE)
VALUE_COLUMNS = ("diff_mean", "diff_ci_lo", "diff_ci_hi", "p_raw", "p_holm")


class ConfigurationSetMismatchError(ValueError):
    """`summary.csv` and an exploratory contrast family do not cover the same configurations."""


def _check_family_covers_summary(summary_configs: pd.Index, family: pd.DataFrame, reference: str) -> None:
    """The join would leave NaN rows (or drop contrasts) if the two configuration sets differed."""
    in_family = set(family["config_id"]) | {reference}
    if set(summary_configs) != in_family:
        raise ConfigurationSetMismatchError(
            f"{vs_family_name(reference)}: only in summary.csv {sorted(set(summary_configs) - in_family)}, only in "
            f"the contrasts {sorted(in_family - set(summary_configs))}")


def table_s8_values(runs_root: Path = RUNS_ROOT) -> pd.DataFrame:
    """Index config_id, ordered by pooled `rmse_mean` (plus `n_participants`); per reference `<value>_vs_<ref>` and
    `n_contrasts_vs_<ref>` (the family size Holm used)."""
    pooled = read_summary(A1_POOLED.run_id, runs_root=runs_root)
    contrasts = aim1_contrasts(runs_root=runs_root)
    ordered = pooled[["n_participants", "rmse_mean"]].sort_values("rmse_mean", kind="stable")
    per_reference = []
    for r in REFERENCES:
        family = contrasts[contrasts["family"] == vs_family_name(r)]
        _check_family_covers_summary(ordered.index, family, r)
        per_reference.append(family.set_index("config_id").loc[:, list(VALUE_COLUMNS)].add_suffix(f"_vs_{r}")
                             .assign(**{f"n_contrasts_vs_{r}": len(family)}))
    return ordered.join(per_reference)


def _cells(config: str, v: pd.Series, reference: str) -> list[str]:
    if config == reference:
        return [EMPTY, EMPTY]
    suffix = f"_vs_{reference}"
    return [format_diff_ci(v[f"diff_mean{suffix}"], v[f"diff_ci_lo{suffix}"], v[f"diff_ci_hi{suffix}"]),
            format_p(v[f"p_holm{suffix}"])]


def _family_sizes(values: pd.DataFrame) -> str:
    """Family sizes from the contrasts themselves; the reference row has no contrast, so it is skipped."""
    sizes = [int(values[f"n_contrasts_vs_{r}"].dropna().iloc[0]) for r in REFERENCES]
    return str(sizes[0]) if len(set(sizes)) == 1 else " and ".join(map(str, sizes))


def format_table(values: pd.DataFrame) -> str:
    """Markdown: configuration, then Δ [95 % CI] and Holm p per reference."""
    headers = ["Configuration", *(h for r in REFERENCES for h in (f"Δ vs {r} [95 % CI]", f"Holm p vs {r}"))]
    lines = ["| " + " | ".join(headers) + " |", "|---" + "|---:" * (len(headers) - 1) + "|"]
    lines += ["| " + " | ".join([f"`{config}`", *(c for r in REFERENCES for c in _cells(config, v, r))]) + " |"
              for config, v in values.iterrows()]
    n_pooled, n_contrasts = int(values["n_participants"].iloc[0]), _family_sizes(values)
    note = ("Values in mL·min⁻¹. Δ: mean paired difference across participants (configuration − reference; "
            f"pooled leave-one-subject-out, n = {n_pooled}) with its 95 % t-CI (not adjusted). p: two-sided paired "
            "t-test, "
            f"Holm-adjusted within each exploratory family ({n_contrasts} contrasts per reference). Rows ordered by "
            "pooled RMSE.")
    return "\n".join(lines) + f"\n\n{note}\n"


def write_table_s8_contrasts(out_dir: Path = PAPER_ROOT, runs_root: Path = RUNS_ROOT) -> tuple[Path, Path]:
    """Table S8 contrast columns → `<out_dir>/table_s8_contrasts.md`, unrounded values → `.csv`."""
    values = table_s8_values(runs_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    values_path, table_path = out_dir / VALUES_NAME, out_dir / TABLE_NAME
    values.to_csv(values_path)
    table_path.write_text(format_table(values), encoding="utf-8")
    return values_path, table_path
