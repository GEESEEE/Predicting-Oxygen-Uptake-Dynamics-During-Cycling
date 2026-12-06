"""Reproduces the paper's analyses, stage by stage. Every stage needs `data/raw/` (not public; see README).

Training is resumable per fold: rerunning a stage skips finished folds. Comment out stages that are already done.
"""
from __future__ import annotations

import logging

from figures.aim1_dot_plot import write_aim1_dot_plot
from figures.aim1_key_configurations import write_aim1_key_configurations
from figures.aim2_generalisation import write_aim2_generalisation
from figures.prediction_examples import write_prediction_examples
from figures.study_design import write_study_design
from figures.table1 import write_table1
from figures.table_s8_contrasts import write_table_s8_contrasts
from inventory.__main__ import main as inventory_main
from inventory.build_inclusion import main as inclusion_main
from pipeline.aim1_contrasts import write_aim1_contrasts
from pipeline.aim2 import run_left_out, run_transfer
from pipeline.aim2_contrasts import write_aim2_contrasts
from pipeline.aim2_outcome import write_outcome
from pipeline.evaluate import evaluate
from pipeline.residuals import write_residuals
from pipeline.runs import A1_RUNS, A1_SHORT_RUNS, A2A_ARMS, A2B_ARMS, A2C_TRANSFERS
from pipeline.train import run

PIPELINE_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def prepare_inclusion() -> None:
    """Data inventory → outputs/inventory/; inclusion verdicts → inventory/inclusion/inclusion.csv (committed, so
    this stage only regenerates it)."""
    inventory_main([])
    inclusion_main()


def aim1() -> None:
    """Aim 1: 46 configurations x 5 seeds, LOSO, pooled and per cohort → outputs/runs/<run_id>/. Primary runs at
    lr 5e-5 x 30 epochs, then the training-setting sensitivity runs at lr 5e-4 x 1 epoch."""
    for spec in (*A1_RUNS, *A1_SHORT_RUNS):
        run(spec)
        evaluate(spec)


def aim2() -> None:
    """Aim 2: cohort transfer (2c; compared with the evaluated within-cohort Aim 1 runs), then the left-out
    PRBS level (2a) and protocol (2b) arms → outputs/runs/<run_id>/; paired outcome → outputs/aim2/."""
    for transfer in A2C_TRANSFERS:
        run_transfer(transfer)
        evaluate(transfer.run)
    for arm in (*A2A_ARMS, *A2B_ARMS):
        run_left_out(arm)
        evaluate(arm.run)
    write_outcome(A2A_ARMS + A2B_ARMS, A2C_TRANSFERS)


def statistics() -> None:
    """Paired contrasts (Aim 1, Aim 2) → outputs/paper/; residual analyses of A1_pooled → outputs/residuals/."""
    write_aim1_contrasts()
    write_aim2_contrasts()
    write_residuals()


def display_items() -> None:
    """Tables and figures → outputs/paper/."""
    write_table1()
    write_study_design()
    write_aim1_dot_plot()
    write_aim1_key_configurations()
    write_table_s8_contrasts()
    write_aim2_generalisation()
    write_prediction_examples()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format=PIPELINE_LOG_FORMAT)
    prepare_inclusion()
    aim1()
    aim2()
    statistics()
    display_items()
