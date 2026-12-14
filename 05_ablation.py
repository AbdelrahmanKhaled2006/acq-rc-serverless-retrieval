"""Offline feature ablation for the learned controller (paper Table 7).
Query-feature groups are removed by zeroing columns (constant columns are ignored by the trees).
The state features (cold start, recent P95) exist only in the live runs: compare
`04_online_run.py --state-aware` with `--no-state` for that part (Table 5)."""
import argparse, importlib
import numpy as np, pandas as pd
ev = importlib.import_module("03_evaluate")
F = ev.FEATS   # ['ntok','digit_share','upper_share','stop_share','quoted','qword','mean_idf','max_idf']
GROUPS = {
    "All features": [],
    "Without IDF features": [F.index("mean_idf"), F.index("max_idf")],
    "IDF features only": [i for i, f in enumerate(F) if f not in ("mean_idf", "max_idf")],
    "Query length only": [i for i, f in enumerate(F) if f != "ntok"],
}
ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True); ap.add_argument("--tag", default="base")
ap.add_argument("--lamL", type=float, default=0.05); ap.add_argument("--lamC", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
qids, variants, NDCG, REC, LAT, X = ev.load_runs(a.table, a.tag)
rows = []
for name, drop in GROUPS.items():
    X2 = X.copy(); X2[:, drop] = 0.0
    ch, folds = ev.cv_choices(qids, variants, NDCG, REC, LAT, X2, a.lamL, a.lamC, 5, a.seed)
    nd, rc, lat = ev.realised(ch["ACQ-RC-Learned"], qids, variants, NDCG, REC, LAT, folds)
    r = ev.summarise(name, ch["ACQ-RC-Learned"], nd, rc, lat, rng, nboot=300)
    rows.append({k: r[k] for k in ["method", "ndcg10", "p95_ms", "cost_per_1k"]})
out = pd.DataFrame(rows).rename(columns={"method": "variant"})
out.to_csv(f"results/{a.table}_{a.tag}_ablation.csv", index=False)
print(ev.show(out))
