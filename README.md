# Adaptive Cost–Quality Retrieval Controller (ACQ-RC)

Reproducibility code and available summary outputs for the manuscript:
**“Adaptive Hybrid Retrieval in Serverless PostgreSQL: Joint Optimization of Relevance, Tail Latency, and Query Cost.”**

## Repository contents

- `01_load_data.py` — downloads a BEIR collection, creates embeddings, and loads the selected PostgreSQL table.
- `02_run_strategies.py` — runs the retrieval strategies for a table and records measurements.
- `03_evaluate.py` — evaluates the collected runs and writes evaluation outputs.
- `04_online_run.py` — runs online/concurrency and idle-gap experiments.
- `05_ablation.py` — evaluates feature-group ablations.
- `06_make_outputs.py` — generates summary outputs and the Pareto figure.
- `common.py` — shared retrieval, feature, and utility functions.
- `make_filter_ids.py` — creates deterministic synthetic filter identifiers.
- `selftest.py` — offline smoke test using synthetic data; it does not reproduce database experiments.
- `results/` — summary CSV outputs and `Figure_1.pdf` included in this archive.
- `paper/` — manuscript files.

The archive does **not** contain per-query raw run logs or a separate experiment-configuration archive. Do not describe those materials as deposited in this repository unless they are added in a future release.

## Requirements

Install the dependencies:

```bash
pip install -r requirements.txt
```

Set the database connection and cost assumptions in the environment:

```bash
export DATABASE_URL="postgresql://<user>:<password>@<host>/<database>?sslmode=require"
export CU_SIZE=0.25
export PRICE_CU_HOUR=0.106
```

Use the database provider's current connection-string format and keep credentials out of source control.

## Offline check

```bash
python selftest.py
```

This verifies selected evaluation logic on synthetic data only. It is not evidence that the live PostgreSQL experiments have been rerun.

## Example live workflow

Run commands from the directory containing these scripts.

1. Load SciFact into a table named `docs_scifact`:

```bash
python 01_load_data.py --dataset scifact --table docs_scifact
```

2. Run the retrieval strategies. The script accepts `--table`, `--reps`, `--alphas`, `--ef`, `--filter-pct`, `--tag`, and `--seed`; it does not accept `--dataset` or `--out`:

```bash
python 02_run_strategies.py --table docs_scifact --reps 5 --alphas 0.3 0.5 0.7 --tag base
```

3. Evaluate the saved run tag. The evaluator accepts `--table` and `--tag` (plus its documented tuning and filter options); it does not accept `--runs`, `--dataset`, or `--out`:

```bash
python 03_evaluate.py --table docs_scifact --tag base
```

4. Generate summary outputs:

```bash
python 06_make_outputs.py --table docs_scifact --tag base
```

For online tests, ablations, and filtered runs, inspect each script's command-line help before execution:

```bash
python 04_online_run.py --help
python 05_ablation.py --help
python make_filter_ids.py --help
```

## Reproducibility and interpretation notes

- The live experiment scripts require a configured PostgreSQL database and may incur compute/storage usage.
- The offline self-test uses synthetic data and must not be presented as a reproduction of reported experimental results.
- Reported manuscript results should be tied to retained raw run records and exact configuration files. Those records are not included in this archive snapshot.
- Synthetic filter labels are not equivalent to real-world metadata distributions.


## Submission note

The manuscript's corresponding author has not yet been designated. The four authors must confirm the corresponding author and provide that author's correct institutional email before submission. This repository snapshot does not include raw per-query run logs or a separate experiment-configuration archive.


## Journal submission preparation

This archive includes a reviewer-facing anonymized manuscript, separate title page, and draft cover letter for Information Processing & Management. Before submission, insert the corresponding author's correct email, create and test an anonymized repository link, and obtain all four authors' approval of author order, CRediT roles, declarations, and the cover-letter statements. The reviewer-facing manuscript intentionally does not expose the public GitHub URL.
