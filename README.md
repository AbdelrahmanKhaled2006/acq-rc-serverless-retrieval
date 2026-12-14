# Adaptive Cost–Quality Retrieval Controller (ACQ-RC)

Reproducible code, configuration, and evaluation artifacts for the paper:
**"Adaptive Hybrid Retrieval in Serverless PostgreSQL: Joint Optimization of Relevance, Tail Latency, and Query Cost"**  
*Abdelrahman Khaled, Karim Mostafa, Basem Sayyad, Eman Gamal, Noha Magdy\** (Faculty of Computers and Artificial Intelligence, Hurghada University)  
\*Corresponding author: `noha.magdy.0066@csai.hurghada.edu.eg`

Repository URL: `https://github.com/AbdelrahmanKhaled2006/acq-rc-serverless-retrieval.git`

## Repository Contents

- `01_load_data.py` — Downloads BEIR datasets (`scifact`, `nfcorpus`, `scidocs`, `fiqa`), computes 384-d `all-MiniLM-L6-v2` embeddings, and builds `pgvector` HNSW and `lakebase_bm25` indexes in PostgreSQL.
- `02_run_strategies.py` — Executes `LEX`, `VEC`, `HYB-RRF`, and `HYB-W` strategies across repetitions, measuring client end-to-end latency, embedding time, network RTT, and server-side `EXPLAIN ANALYZE` execution time.
- `03_evaluate.py` — Computes NDCG@10, Recall@10, P50/P95/P99 latency, and estimated compute cost, and evaluates `ACQ-RC-Rule`, `ACQ-RC-Learned`, `ACQ-RC-Quality`, and the per-query oracle via 5-fold cross-validation.
- `04_online_run.py` — Evaluates state-aware vs. state-blind routing under concurrent clients (1, 4, 16) and cold-start suspension after idle gaps.
- `05_ablation.py` — Runs query-feature group ablations for `ACQ-RC-Learned`.
- `06_make_outputs.py` — Generates summary tables and Pareto frontier plots (`Figure_1.pdf`).
- `common.py` — Shared feature extraction, retrieval SQL queries, and utility scoring functions.
- `make_filter_ids.py` — Generates deterministic synthetic filter labels for selectivity experiments (50%, 10%, 1%).
- `selftest.py` — Offline smoke test verifying the evaluation pipeline on synthetic data.
- `requirements.txt` — Python dependencies.
- `results/` — Reference SciFact summary, Pareto sweep, ablation CSV outputs, and `Figure_1.pdf`.
- `paper/Adaptive_Hybrid_Retrieval_in_Serverless_PostgreSQL_Final.docx` — Latest manuscript draft included in the submission bundle.

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   export DATABASE_URL="postgresql://<user>:<password>@<host>.neon.tech/neondb?sslmode=require"
   export CU_SIZE=0.25
   export PRICE_CU_HOUR=0.106
   ```

3. **Run offline self-test:**
   ```bash
   python selftest.py
   ```

4. **Load dataset and run experiments (example: SciFact):**
   ```bash
   python 01_load_data.py --dataset scifact --table docs_scifact
   python 02_run_strategies.py --dataset scifact --table docs_scifact --reps 5 --out runs_scifact.csv
   python 03_evaluate.py --runs runs_scifact.csv --dataset scifact --out results/docs_scifact_base
   ```
