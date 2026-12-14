# Adaptive Cost–Quality Retrieval Controller (ACQ-RC)

Code and evaluation artifacts for the research project:

**Adaptive Hybrid Retrieval in Serverless PostgreSQL: Joint Optimization of Relevance, Tail Latency, and Query Cost**

## Authors

- Abdelrahman Khaled
- Karim Mostafa
- Basem Sayyad
- Eman Gamal

Faculty of Computers and Artificial Intelligence, Hurghada University, Egypt.

## Project Overview

ACQ-RC is an adaptive retrieval controller designed to select among lexical, vector, and hybrid retrieval strategies. The project evaluates retrieval quality, latency, and estimated database compute cost in a PostgreSQL environment.

The implemented retrieval strategies are:

- `LEX` — lexical retrieval.
- `VEC` — vector retrieval.
- `HYB_RRF` — hybrid retrieval using Reciprocal Rank Fusion.
- `HYB_W` — weighted hybrid retrieval, evaluated with configurable alpha values.

The evaluation pipeline also includes rule-based, learned, and quality-oriented controllers, as well as an oracle reference evaluated through cross-validation.

## Repository Structure

| File | Description |
|---|---|
| `01_load_data.py` | Downloads a BEIR dataset, prepares document/query/judgment data, creates embeddings, loads documents into PostgreSQL, and creates the required indexes. |
| `02_run_strategies.py` | Runs the four retrieval strategy families over the queries and records retrieval rankings and latency measurements. |
| `03_evaluate.py` | Replays recorded runs, computes retrieval and latency metrics, evaluates the controllers using cross-validation, and writes summary and Pareto CSV files. |
| `04_online_run.py` | Runs selected strategies/controllers against the database under configurable concurrency and idle-gap conditions. |
| `05_ablation.py` | Performs feature-group ablation for the learned controller. |
| `06_make_outputs.py` | Generates paper-oriented tables and Pareto-frontier figures from existing result CSV files. |
| `common.py` | Shared database, retrieval, feature-extraction, and evaluation utilities. |
| `make_filter_ids.py` | Generates deterministic document IDs for the synthetic filter-selectivity experiments. |
| `selftest.py` | Runs an offline smoke test of the evaluation pipeline using synthetic data. |
| `requirements.txt` | Python dependencies. |
| `Figure_1.pdf` | Figure artifact currently included in the repository. |
| `docs_scifact_base_summary.csv` | Reference SciFact summary results currently included in the repository. |
| `docs_scifact_base_pareto.csv` | Reference SciFact Pareto-sweep results currently included in the repository. |
| `docs_scifact_base_ablation.csv` | Reference SciFact ablation results currently included in the repository. |
| `Adaptive_Hybrid_Retrieval_in_Serverless_PostgreSQL_Final.docx` | Manuscript file currently included in the repository. |

## Requirements

- Python 3.10 or later is recommended.
- A PostgreSQL database with the required extensions available to the database user:
  - `vector`
  - `lakebase_text`
- A database connection string supplied through the `DATABASE_URL` environment variable.

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

Set the database connection and compute-pricing parameters in your environment.

Linux/macOS:

```bash
export DATABASE_URL="postgresql://USER:PASSWORD@HOST:PORT/DATABASE?sslmode=require"
export CU_SIZE="0.25"
export PRICE_CU_HOUR="0.106"
```

PowerShell:

```powershell
$env:DATABASE_URL="postgresql://USER:PASSWORD@HOST:PORT/DATABASE?sslmode=require"
$env:CU_SIZE="0.25"
$env:PRICE_CU_HOUR="0.106"
```

Use the compute size and hourly price that match the environment being evaluated. The values above are example configuration values; they should not be interpreted as a current provider quote.

## Offline Self-Test

The offline smoke test does not require a live database:

```bash
python selftest.py
```

This test checks the evaluation pipeline using synthetic data. It does not reproduce the database-backed experiments or their measurements.

## Experiment Workflow

The following commands describe the database-backed workflow. They are provided for reproducibility and are **not required** to inspect the result CSV files already committed to this repository.

### 1. Load a BEIR dataset

Example using SciFact:

```bash
python 01_load_data.py --dataset scifact --table docs_scifact
```

The loader downloads the selected BEIR dataset, creates 384-dimensional embeddings using `sentence-transformers/all-MiniLM-L6-v2`, and creates the PostgreSQL table and indexes.

**Important:** the loader executes `DROP TABLE IF EXISTS` for the target table before recreating it. Do not run it against a table containing data you need to preserve. Dataset loading and experiment execution require sufficient database storage.

### 2. Run the retrieval strategies

```bash
python 02_run_strategies.py --table docs_scifact --reps 5
```

The run file is written automatically to:

```text
results/docs_scifact_base_runs.csv
```

To use a different output tag:

```bash
python 02_run_strategies.py --table docs_scifact --reps 5 --tag experiment_name
```

The output is then:

```text
results/docs_scifact_experiment_name_runs.csv
```

The `--alphas` option controls the alpha values evaluated for `HYB_W`. Its default values are `0.3 0.5 0.7`.

### 3. Evaluate the recorded runs

For the default `base` tag:

```bash
python 03_evaluate.py --table docs_scifact
```

For a custom tag:

```bash
python 03_evaluate.py --table docs_scifact --tag experiment_name
```

The evaluation script reads the corresponding `results/<table>_<tag>_runs.csv` file and writes:

```text
results/docs_scifact_base_summary.csv
results/docs_scifact_base_pareto.csv
results/controllers_docs_scifact_base.joblib
```

The script uses five-fold cross-validation by default. The number of folds, random seed, and utility weights can be configured through its command-line options.

### 4. Optional online evaluation

The online runner requires the database-backed dataset and a controller artifact produced by the evaluation step when a controller method is selected.

Example:

```bash
python 04_online_run.py --table docs_scifact --method HYB_RRF --concurrency 4
```

Example using the learned controller with state-aware routing:

```bash
python 04_online_run.py --table docs_scifact --method LEARNED --concurrency 16 --state-aware
```

The script supports concurrency tests and idle-gap experiments. It writes its measurements under `results/`.

### 5. Optional feature ablation

```bash
python 05_ablation.py --table docs_scifact --tag base
```

The ablation output is written to:

```text
results/docs_scifact_base_ablation.csv
```

### 6. Generate paper-oriented outputs

After the summary and Pareto CSV files exist:

```bash
python 06_make_outputs.py --table docs_scifact --tag base
```

Generated files are written to `paper_outputs/`, including a table in CSV/Markdown format and a Pareto figure in PDF/PNG format.

## Metrics and Cost Interpretation

The evaluation code reports retrieval metrics including `NDCG@10` and `Recall@10`, latency percentiles including `P50`, `P95`, and `P99`, and estimated compute cost.

The cost calculation is an estimate derived from server-side execution time and the configured compute size/hourly price. It is not an actual provider invoice or a direct measurement of billed charges. Client-side latency and server-side execution time are tracked separately in the experiment pipeline.

## Existing Results and Reproduction Notes

The repository includes selected SciFact summary, Pareto, and ablation CSV files. These committed files can be inspected without loading another dataset or running new database experiments.

Full reproduction of database-backed measurements requires access to a compatible PostgreSQL environment, the required extensions, the dataset, and sufficient database storage. Results may vary with database configuration, hardware/service conditions, network conditions, and software versions.

The offline self-test verifies the evaluation pipeline only; it does not independently validate the stored experimental measurements.

## Notes on Data and Storage

Dataset loading creates database tables and indexes and may require substantial storage, especially for vector embeddings and indexes. Check available database capacity before running the loader. If the database is at its storage limit, use the already committed result artifacts for inspection and do not rerun data-loading or database-backed experiments until sufficient capacity is available.

## Citation

If you use this code or its artifacts in academic work, please cite the associated manuscript:

> Khaled, A., Mostafa, K., Sayyad, B., & Gamal, E. *Adaptive Hybrid Retrieval in Serverless PostgreSQL: Joint Optimization of Relevance, Tail Latency, and Query Cost.*

Please verify the final bibliographic details and publication status before citing it as a published article.

## Repository

https://github.com/AbdelrahmanKhaled2006/acq-rc-serverless-retrieval
