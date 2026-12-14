"""Offline (replay) evaluation of all methods with K-fold cross-validation.

Reads  results/<table>_<tag>_runs.csv  (from 02_run_strategies.py).
Writes results/<table>_<tag>_summary.csv, _pareto.csv, controllers_<table>_<tag>.joblib
Everything tuned (HYB_W alpha, rule thresholds, learned model) is fit on training folds only.
"""
import argparse, itertools, json, os
import numpy as np, pandas as pd, joblib
from scipy.stats import wilcoxon
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import KFold
from common import (STRATS, FEATS, load_split, ndcg_at_k, recall_at_k, query_features, CU, PRICE_PER_CU_HOUR)

IX = {s: i for i, s in enumerate(STRATS)}
HYB_RRF = IX["HYB_RRF"]

class Const:
    def __init__(self, c): self.c = c
    def predict(self, X): return np.full(len(X), self.c)

def load_runs(table, tag, filter_pct=0):
    queries, qrels, idf, dflt = load_split(table)
    keep = None
    if filter_pct:
        # filtered search: only documents that pass the filter can be returned, so judgments are restricted to them
        # and queries left with no relevant document inside the filter are dropped (otherwise NDCG is ~0 by construction)
        ids = set(json.load(open(os.path.join("data", table, f"filter_{filter_pct}_ids.json"))))
        qrels = {q: {d: g for d, g in r.items() if d in ids} for q, r in qrels.items()}
        keep = {q for q, r in qrels.items() if any(g > 0 for g in r.values())}
        print(f"filter {filter_pct}%: {len(keep)} of {len(queries)} queries keep at least one relevant document")
    df = pd.read_csv(f"results/{table}_{tag}_runs.csv", dtype={"qid": str, "alpha": str}, keep_default_na=False)
    if keep is not None:
        df = df[df.qid.isin(keep)].copy()
    df["variant"] = np.where(df.strat == "HYB_W", "HYB_W@" + df.alpha, df.strat)
    df["ids_l"] = df.ids.str.split()
    df["ndcg"] = [ndcg_at_k(i, qrels[q]) for i, q in zip(df.ids_l, df.qid)]
    df["rec"] = [recall_at_k(i, qrels[q]) for i, q in zip(df.ids_l, df.qid)]
    qids = sorted(df.qid.unique())
    variants = sorted(df.variant.unique())
    reps = df.rep.nunique()
    NDCG, REC, LAT = {}, {}, {}
    for v in variants:
        d = df[df.variant == v]
        NDCG[v] = d.groupby("qid").ndcg.mean().reindex(qids).values
        REC[v] = d.groupby("qid").rec.mean().reindex(qids).values
        cl = np.vstack([d[d.qid == q].sort_values("rep").total_ms.values[:reps] for q in qids])
        if "server_ms" in d.columns:
            sv = np.vstack([d[d.qid == q].sort_values("rep").server_ms.values[:reps] for q in qids]).astype(float)
        else:
            sv = cl.copy()
        if np.isnan(sv).any():
            print("WARNING: missing server_ms for", v, "- falling back to client time for those rows (cost is overestimated)")
            sv = np.where(np.isnan(sv), cl, sv)
        LAT[v] = np.stack([cl, sv], axis=-1)
    X = np.array([query_features(queries[q], idf, dflt) for q in qids])
    return qids, variants, NDCG, REC, LAT, X

def cost_q(lat_ms):       # dollars per query from DB compute-seconds (server-side time, single-client replay)
    return lat_ms / 1000 * CU / 3600 * PRICE_PER_CU_HOUR

def per_fold_columns(variants, NDCG, REC, LAT, tr):
    """Resolve the 4 strategy columns; HYB_W alpha is chosen on the training queries."""
    hw = [v for v in variants if v.startswith("HYB_W@")]
    best_hw = max(hw, key=lambda v: NDCG[v][tr].mean())
    cols = {"LEX": "LEX", "VEC": "VEC", "HYB_RRF": "HYB_RRF", "HYB_W": best_hw}
    nd = np.column_stack([NDCG[cols[s]] for s in STRATS])
    rc = np.column_stack([REC[cols[s]] for s in STRATS])
    lat = np.stack([LAT[cols[s]] for s in STRATS], axis=1)          # (n, 4, reps, 2): client ms, server ms
    return best_hw, nd, rc, lat

def utility(nd, lat, tr, lamL, lamC):
    lmean = lat[..., 0].mean(axis=2); smean = lat[..., 1].mean(axis=2)   # latency = client; cost = server time
    Lref = np.median(lmean[tr, HYB_RRF]); Cref = np.median(cost_q(smean[tr, HYB_RRF]))
    U = nd - lamL * lmean / Lref - lamC * cost_q(smean) / Cref
    U = U.copy(); U[:, HYB_RRF] += 1e-9                              # tie-break toward default hybrid
    return U, Lref, Cref

def fit_rule(X, U, tr):
    Xt, Ut = X[tr], U[tr]
    best, best_p = -1e9, None
    mx = np.quantile(Xt[:, 7], [.5, .6, .7, .8, .9]); mm = np.quantile(Xt[:, 6], [.1, .2, .3, .4, .5])
    for lo, hi, lg, lm in itertools.product([2, 3, 4, 6], mx, [8, 10, 12, 16], mm):
        ch = rule_predict(Xt, dict(lo=lo, hi=hi, lg=lg, lm=lm))
        sc = Ut[np.arange(len(Ut)), ch].mean()
        if sc > best: best, best_p = sc, dict(lo=lo, hi=hi, lg=lg, lm=lm)
    return best_p

def rule_predict(X, p):
    ch = np.full(len(X), HYB_RRF)
    ch[(X[:, 0] >= p["lg"]) & (X[:, 6] <= p["lm"])] = IX["VEC"]
    ch[(X[:, 0] <= p["lo"]) & (X[:, 7] >= p["hi"])] = IX["LEX"]
    return ch

def fit_learned(X, U, tr, seed=0):
    y = U[tr].argmax(axis=1)
    if len(set(y)) == 1: return Const(int(y[0]))
    return GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=seed).fit(X[tr], y)

def cv_choices(qids, variants, NDCG, REC, LAT, X, lamL, lamC, k=5, seed=0, save=None):
    n = len(qids); out = {m: np.zeros(n, int) for m in ["ACQ-RC-Rule", "ACQ-RC-Learned", "ACQ-RC-Quality", "Oracle"]}
    hw_choice = {}; folds = []
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(np.arange(n)):
        best_hw, nd, rc, lat = per_fold_columns(variants, NDCG, REC, LAT, tr)
        U, Lref, Cref = utility(nd, lat, tr, lamL, lamC)
        Uq, _, _ = utility(nd, lat, tr, 0.0, 0.0)
        rp = fit_rule(X, U, tr)
        m_l, m_q = fit_learned(X, U, tr, seed), fit_learned(X, Uq, tr, seed)
        out["ACQ-RC-Rule"][te] = rule_predict(X[te], rp)
        out["ACQ-RC-Learned"][te] = m_l.predict(X[te])
        out["ACQ-RC-Quality"][te] = m_q.predict(X[te])
        out["Oracle"][te] = U[te].argmax(axis=1)
        hw_choice[tuple(te)] = best_hw
        folds.append(dict(test_idx=te, alpha_variant=best_hw, rule=rp, learned=m_l, quality=m_q, Lref_ms=Lref))
    if save: joblib.dump(dict(qids=qids, folds=folds, lamL=lamL, lamC=lamC, strats=STRATS, feats=FEATS), save)
    return out, folds

def realised(choice, qids, variants, NDCG, REC, LAT, folds_alpha):
    """Per-query metrics for a choice vector; HYB_W uses the alpha of the fold the query is in."""
    n = len(qids); nd = np.zeros(n); rc = np.zeros(n); lat = None
    reps = next(iter(LAT.values())).shape[1]; lat = np.zeros((n, reps, 2))
    for f in folds_alpha:
        cols = {"LEX": "LEX", "VEC": "VEC", "HYB_RRF": "HYB_RRF", "HYB_W": f["alpha_variant"]}
        for i in f["test_idx"]:
            v = cols[STRATS[choice[i]]]
            nd[i], rc[i], lat[i] = NDCG[v][i], REC[v][i], LAT[v][i]
    return nd, rc, lat

def summarise(name, choice, nd, rc, lat, rng, nboot=1000):
    n = len(nd); cl, sv = lat[..., 0], lat[..., 1]; flat = cl.flatten()
    p = lambda a, q: np.percentile(a, q)
    b_nd, b_p95 = [], []
    for _ in range(nboot):
        s = rng.integers(0, n, n)
        b_nd.append(nd[s].mean()); b_p95.append(p(cl[s].flatten(), 95))
    row = dict(method=name, ndcg10=nd.mean(), ndcg10_lo=np.percentile(b_nd, 2.5), ndcg10_hi=np.percentile(b_nd, 97.5),
               recall10=rc.mean(), p50_ms=p(flat, 50), p95_ms=p(flat, 95), p95_lo=np.percentile(b_p95, 2.5),
               p95_hi=np.percentile(b_p95, 97.5), p99_ms=p(flat, 99),
               p50_server_ms=p(sv.flatten(), 50), p95_server_ms=p(sv.flatten(), 95),
               cost_per_1k=cost_q(sv.mean()) * 1000)
    for s in STRATS: row[f"share_{s}"] = float((choice == IX[s]).mean()) if choice is not None else np.nan
    return row

def show(df):
    """Print with 4 significant digits (tiny costs such as 2e-05 USD stay visible)."""
    return df.to_string(index=False, float_format=lambda x: f"{x:.4g}")

def holm(pvals):
    order = np.argsort(pvals); m = len(pvals); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * pvals[i]); adj[i] = min(run, 1.0)
    return adj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True); ap.add_argument("--tag", default="base")
    ap.add_argument("--lamL", type=float, default=0.05); ap.add_argument("--lamC", type=float, default=0.05)
    ap.add_argument("--sweep", type=float, nargs="*", default=[0, 0.02, 0.05, 0.1, 0.2, 0.5])
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--filter-pct", type=int, default=0, help="restrict judgments to documents passing a filter (needs make_filter_ids.py)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    qids, variants, NDCG, REC, LAT, X = load_runs(a.table, a.tag, a.filter_pct)
    print(f"{len(qids)} queries, {next(iter(LAT.values())).shape[1]} reps, variants: {variants}")
    ch, folds = cv_choices(qids, variants, NDCG, REC, LAT, X, a.lamL, a.lamC, a.folds, a.seed,
                           save=f"results/controllers_{a.table}_{a.tag}.joblib")
    rows, per_q = [], {}
    for s in STRATS:
        c = np.full(len(qids), IX[s]); per_q[s] = realised(c, qids, variants, NDCG, REC, LAT, folds)
        rows.append(summarise(s, c, *per_q[s], rng))
    for m in ["ACQ-RC-Quality", "ACQ-RC-Rule", "ACQ-RC-Learned", "Oracle"]:
        per_q[m] = realised(ch[m], qids, variants, NDCG, REC, LAT, folds)
        rows.append(summarise(m, ch[m], *per_q[m], rng))
    sm = pd.DataFrame(rows)
    # Wilcoxon signed-rank on per-query NDCG@10 against two references, Holm-corrected within each family;
    # bootstrap CI (resampling queries) of the NDCG@10 difference to the best fixed strategy HYB_W (non-inferiority view)
    for base in ["HYB_RRF", "HYB_W"]:
        names = [x for x in sm.method if x != base]; ps = []
        for x in names:
            d = per_q[x][0] - per_q[base][0]
            ps.append(1.0 if np.allclose(d, 0) else wilcoxon(d).pvalue)
        adj = dict(zip(names, holm(np.array(ps)))); sm[f"p_vs_{base}_holm"] = sm.method.map(adj)
    dd = []
    for x in sm.method:
        d = per_q[x][0] - per_q["HYB_W"][0]
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
        dd.append((d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
    sm["d_ndcg_vs_HYB_W"], sm["d_lo"], sm["d_hi"] = zip(*dd)
    sm.to_csv(f"results/{a.table}_{a.tag}_summary.csv", index=False)
    print(show(sm))
    # Pareto sweep over lambda (learned controller only)
    par = []
    for lam in a.sweep:
        c2, f2 = cv_choices(qids, variants, NDCG, REC, LAT, X, lam, lam, a.folds, a.seed)
        r = summarise(f"learned_lam={lam}", c2["ACQ-RC-Learned"], *realised(c2["ACQ-RC-Learned"], qids, variants, NDCG, REC, LAT, f2), rng, nboot=200)
        par.append({k: r[k] for k in ["method", "ndcg10", "p95_ms", "cost_per_1k"]} | {"lambda": lam})
    pd.DataFrame(par).to_csv(f"results/{a.table}_{a.tag}_pareto.csv", index=False)
    print("\nPareto sweep:\n", show(pd.DataFrame(par)))

if __name__ == "__main__":
    main()
