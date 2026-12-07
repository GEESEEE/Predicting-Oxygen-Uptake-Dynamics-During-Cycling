# VO₂ estimation from wearable sensors

Analysis code for:

> den Broeder G, Jansen L, Verano Merino M, Postma DBW, Briassouli A, Goulding RP. Predicting oxygen uptake dynamics
> during cycling using artificial intelligence: power versus wearable signals. Manuscript in preparation.

Second-by-second pulmonary oxygen uptake (V̇O₂) is estimated from wearable and ergometer signals (work rate, heart
rate, Tymewear ventilation and breathing rate, NIRS, anthropometrics) with a temporal convolutional network (TCN).
Two cycling datasets are pooled with one harmonised pipeline: cohort 1 (14 participants, Ramp and three PRBS
protocols) and cohort 2 (13 participants, Ramp, PRBS, Interval and Step). In the code they are called `Gies` and
`Lucas`, after the master's theses they come from. Participant IDs are `G01`, `G03`–`G15` and `L01`–`L10`, `L12`–`L14`.

- **Aim 1**: accuracy of every input configuration (46) under leave-one-participant-out (LOSO) cross-validation,
  pooled and within each cohort.
- **Aim 2**: generalisation to a PRBS level (2a) or protocol (2b) left out of training, and across cohorts (2c).

## Repository structure

| Path | Contents |
|---|---|
| `main.py` | Runs every stage of the paper in order (see below). |
| `inventory/` | Loads the raw files of both cohorts, describes what each visit holds, and builds the inclusion verdicts (`inventory/inclusion/inclusion.csv`, committed). |
| `pipeline/` | Preprocessing to a 1 Hz grid, configurations, LOSO folds, TCN training (PyTorch), evaluation, Aim 2, paired contrasts and residual analyses. |
| `figures/` | Tables and figures of the paper and supplement. |
| `tests/` | Unit tests on synthetic data; tests marked `real` need the raw data and are skipped without it. |
| `src2_training_ready/` | The subset of the original cohort 2 code that the pipeline still uses: raw-file loaders, per-visit configuration and breath-cleaning reference functions. |
| `docs/Gies/config.py` | Per-visit configuration of cohort 1 (Tymewear lag, HR source, NIRS notes). |
| `CONTEXT.md` | Glossary of the terms used in the code (cohort, visit, unit, configuration, shared mask, …). |

## Data availability

The participant data are pseudonymised but not public. They are available from the corresponding or first authors on
reasonable request, within the ethics approvals of the two cohorts: the Natural Sciences & Engineering Sciences
ethics committee of the University of Twente (request 240302; cohort 1) and the Scientific and Ethical Review Board
of the Faculty of Behavioural and Movement Sciences, Vrije Universiteit Amsterdam (VCWE-2026-113; cohort 2). The code
expects the data under `data/raw/`:

```
data/raw/Gies/P1/{Ramp,Easy,Medium,Hard}/ + Fitdays-P1.csv
data/raw/Lucas/P01/{Ramp,PRBS,Interval,Step}/ + Fitdays-P01.csv
```

## Installation

Python 3.11. Pinned versions are in `requirements.txt`:

```
pip install -r requirements.txt
```

`requirements.txt` installs the PyTorch wheel for Intel Arc (XPU). For an NVIDIA GPU, install the CUDA wheel of the
same torch version instead; see the comments at the top of the file.

## Reproducing the results

```
python main.py
```

`main.py` runs five stages; comment out the ones already done. Training is resumable per fold.

| Stage | Writes |
|---|---|
| `prepare_inclusion()` | `outputs/inventory/`, `inventory/inclusion/inclusion.csv` |
| `aim1()` | `outputs/runs/A1_*/` (primary and training-setting sensitivity runs) |
| `aim2()` | `outputs/runs/A2*/`, `outputs/aim2/` |
| `statistics()` | `outputs/paper/aim1_contrasts.csv`, `outputs/paper/aim2_contrasts.csv`, `outputs/residuals/` |
| `display_items()` | `outputs/paper/`: participant table, study design, Aim 1 RMSE per configuration, Aim 1 key configurations, Table S8 contrasts, Aim 2 generalisation, cohort-mean predictions |

Training of all Aim 1 and Aim 2 runs takes several days on one GPU. Every run folder holds a manifest with the
training settings, package versions, cache key and git commit.

## Tests

```
pytest
```

## Citation

If you use this code, please cite the paper above and the archived code: [doi:10.5281/zenodo.24904347](https://doi.org/10.5281/zenodo.24904347) (all versions).

## License

MIT; see `LICENSE`.
