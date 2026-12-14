"""Live run: the controller (or a fixed strategy) actually serves queries against Neon.
Use it for RQ2 (concurrency, idle/cold start). Each query is served by the cross-validation fold model that
did NOT train on it (needs results/controllers_<table>_<tag>.joblib from 03_evaluate.py).

Examples
  python 04_online_run.py --table docs_scifact --method HYB_RRF --concurrency 4
  python 04_online_run.py --table docs_scifact --method LEARNED --concurrency 16 --state-aware
  python 04_online_run.py --table docs_scifact --method LEARNED --idle-gap-sec 380 --burst 20 --bursts 3 --state-aware
  (run the same idle test with --no-state and with HYB_RRF to compare)
"""
import argparse, csv, os, random, threading, time, collections
import numpy as np, joblib
from concurrent.futures import ThreadPoolExecutor
from common import STRATS, get_conn, load_split, run_query, safe_table, query_features, ndcg_at_k, CU, PRICE_PER_CU_HOUR
import importlib
ev = importlib.import_module("03_evaluate")

class State:
    def __init__(self): self.lock = threading.Lock(); self.last = None; self.lat = collections.deque(maxlen=50); self.inflight = 0
    def snap(self):
        with self.lock:
            idle = (time.time() - self.last) if self.last else 1e9
            p95 = float(np.percentile(self.lat, 95)) if len(self.lat) >= 20 else 0.0
            return idle, p95, self.inflight
    def start(self):
        with self.lock: self.inflight += 1
    def end(self, ms):
        with self.lock: self.inflight -= 1; self.last = time.time(); self.lat.append(ms)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True); ap.add_argument("--tag", default="base")
    ap.add_argument("--method", required=True, choices=STRATS + ["RULE", "LEARNED", "QUALITY"])
    ap.add_argument("--concurrency", type=int, default=1); ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--state-aware", dest="state", action="store_true"); ap.add_argument("--no-state", dest="state", action="store_false")
    ap.set_defaults(state=False)
    ap.add_argument("--cold-sec", type=float, default=240); ap.add_argument("--p95-factor", type=float, default=1.5)
    ap.add_argument("--idle-gap-sec", type=float, default=0); ap.add_argument("--burst", type=int, default=20); ap.add_argument("--bursts", type=int, default=3)
    ap.add_argument("--ef", type=int, default=100); ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    tbl = safe_table(a.table)
    queries, qrels, idf, dflt = load_split(tbl)
    qids = list(queries); rnd = random.Random(a.seed)

    ctrl, fold_of = None, {}
    if a.method in ("RULE", "LEARNED", "QUALITY"):
        ctrl = joblib.load(f"results/controllers_{tbl}_{a.tag}.joblib")
        for fi, f in enumerate(ctrl["folds"]):
            for i in f["test_idx"]: fold_of[ctrl["qids"][i]] = fi
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2"); model.encode(["warm up"])
    enc_lock = threading.Lock(); st = State(); tl = threading.local()

    def conn():
        if not hasattr(tl, "c"):
            tl.c = get_conn(); tl.c.execute(f"SET hnsw.ef_search = {a.ef}")
        return tl.c

    def choose(qid):
        x = np.array([query_features(queries[qid], idf, dflt)])
        alpha = a.alpha
        if ctrl is None: s = STRATS.index(a.method); stressed = False
        else:
            f = ctrl["folds"][fold_of[qid]]
            s = int({"RULE": lambda: ev.rule_predict(x, f["rule"])[0], "LEARNED": lambda: f["learned"].predict(x)[0],
                     "QUALITY": lambda: f["quality"].predict(x)[0]}[a.method]())
            alpha = float(f["alpha_variant"].split("@")[1])
            idle, p95, infl = st.snap()
            stressed = a.state and (idle > a.cold_sec or (p95 > a.p95_factor * f["Lref_ms"]))
            if stressed and STRATS[s] in ("HYB_RRF", "HYB_W"):          # downgrade to the cheaper single path
                s = STRATS.index("LEX") if x[0, 7] >= f["rule"]["hi"] else STRATS.index("VEC")
        return STRATS[s], alpha, stressed

    def serve(item):
        pos, qid = item
        strat, alpha, stressed = choose(qid)
        st.start(); t0 = time.perf_counter(); em = 0.0
        qv = None
        if strat != "LEX":
            with enc_lock:
                te = time.perf_counter(); qv = model.encode([queries[qid]], normalize_embeddings=True)[0].astype(np.float32)
                em = (time.perf_counter() - te) * 1000
        ids, db = run_query(conn(), strat, tbl, queries[qid], qv, None, alpha)
        total = (time.perf_counter() - t0) * 1000; st.end(total)
        return dict(ts=time.time(), pos=pos, qid=qid, strat=strat, db_ms=db, embed_ms=em, total_ms=total,
                    ndcg=ndcg_at_k(ids, qrels[qid]), stressed=int(stressed))

    rows, busy = [], 0.0
    if a.idle_gap_sec > 0:                                     # cold-start experiment, sequential bursts
        for b in range(a.bursts):
            print(f"sleeping {a.idle_gap_sec}s so compute suspends ..."); time.sleep(a.idle_gap_sec)
            batch = rnd.sample(qids, min(a.burst, len(qids))); t0 = time.perf_counter()
            for p, q in enumerate(batch): r = serve((p, q)); r["burst"] = b; rows.append(r)
            busy += time.perf_counter() - t0
    else:
        work = []
        for _ in range(a.passes): o = qids[:]; rnd.shuffle(o); work += list(enumerate(o))
        t0 = time.perf_counter()
        with ThreadPoolExecutor(a.concurrency) as ex: rows = list(ex.map(serve, work))
        busy = time.perf_counter() - t0                        # closed loop: compute is active the whole run

    os.makedirs("results", exist_ok=True)
    name = f"results/{tbl}_{a.tag}_online_{a.method}_c{a.concurrency}{'_idle' if a.idle_gap_sec else ''}{'_state' if a.state else ''}.csv"
    with open(name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    lat = np.array([r["total_ms"] for r in rows]); n = len(rows)
    cost1k = busy / n * 1000 * CU / 3600 * PRICE_PER_CU_HOUR
    print(f"{name}\n n={n} NDCG@10={np.mean([r['ndcg'] for r in rows]):.4f} P50={np.percentile(lat,50):.1f} "
          f"P95={np.percentile(lat,95):.1f} P99={np.percentile(lat,99):.1f} ms  est.cost/1k=${cost1k:.5f} (estimate)")
    if a.idle_gap_sec:
        first = [r["total_ms"] for r in rows if r["pos"] == 0]
        print(f" first query after idle: mean {np.mean(first):.0f} ms; positions 1-4 mean "
              f"{np.mean([r['total_ms'] for r in rows if 1 <= r['pos'] <= 4]):.0f} ms")

if __name__ == "__main__":
    main()
