"""Run all 4 strategies on every query, several repetitions, and log ranking + latency.

Example:  python 02_run_strategies.py --table docs_scifact --reps 5
          python 02_run_strategies.py --table docs_scifact --reps 5 --filter-pct 10 --tag f10
"""
import argparse, csv, os, random, time
import numpy as np, psycopg
from common import STRATS, get_conn, load_split, run_query, safe_table, server_ms, measure_rtt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--ef", type=int, default=100)
    ap.add_argument("--filter-pct", type=int, default=0, help="synthetic filter selectivity in percent (0 = none)")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    tbl = safe_table(a.table)
    queries, _, _, _ = load_split(tbl)
    flt = f"cat < {a.filter_pct}" if a.filter_pct else None

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    qids = list(queries)
    # query embedding time is measured per query and charged to VEC/HYB (LEX does not need it)
    embs, embed_ms = {}, {}
    model.encode(["warm up"])
    for q in qids:
        t0 = time.perf_counter()
        embs[q] = model.encode([queries[q]], normalize_embeddings=True)[0].astype(np.float32)
        embed_ms[q] = (time.perf_counter() - t0) * 1000

    def connect():
        c = get_conn()
        c.execute(f"SET hnsw.ef_search = {a.ef}")      # every new connection gets the same setting
        return c
    conn = connect()

    def retry(fn, *args):
        """Run fn(conn, ...). If the connection dropped, reconnect (same settings) and try again."""
        nonlocal conn
        for attempt in range(5):
            try:
                return fn(conn, *args)
            except (psycopg.OperationalError, psycopg.InterfaceError) as e:
                print("connection problem, reconnecting:", repr(e)[:110])
                time.sleep(3 * (attempt + 1))
                try: conn.close()
                except Exception: pass
                try: conn = connect()
                except Exception as e2: print("reconnect failed:", repr(e2)[:110])
        raise RuntimeError("database unreachable after 5 retries; the CSV written so far is partial")

    rtt = measure_rtt(conn)
    print(f"network round trip (SELECT 1), median: {rtt:.1f} ms  <- write this in the paper (Section 4.1)")
    os.makedirs("results", exist_ok=True)
    open(f"results/{tbl}_{a.tag}_rtt.txt", "w").write(f"{rtt:.2f}\n")
    variants = [("LEX", 0.5), ("VEC", 0.5), ("HYB_RRF", 0.5)] + [("HYB_W", al) for al in a.alphas]
    for q in qids[:10]:                                   # warm the buffer cache a little
        for s, al in variants:
            retry(run_query, s, tbl, queries[q], embs[q], flt, al)

    os.makedirs("results", exist_ok=True)
    out = f"results/{tbl}_{a.tag}_runs.csv"
    rnd = random.Random(a.seed)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rep", "qid", "strat", "alpha", "ids", "db_ms", "embed_ms", "total_ms", "server_ms"])
        for rep in range(a.reps):
            order = qids[:]
            rnd.shuffle(order)
            for q in order:
                vs = variants[:]
                rnd.shuffle(vs)                           # avoid order effects between strategies
                for s, al in vs:
                    ids, db_ms = retry(run_query, s, tbl, queries[q], embs[q], flt, al)
                    em = 0.0 if s == "LEX" else embed_ms[q]
                    sv = retry(server_ms, s, tbl, queries[q], embs[q], flt, al)
                    w.writerow([rep, q, s, al if s == "HYB_W" else "", " ".join(ids),
                                f"{db_ms:.3f}", f"{em:.3f}", f"{db_ms + em:.3f}", f"{sv:.3f}"])
            print(f"rep {rep + 1}/{a.reps} done")
    print("wrote", out)

if __name__ == "__main__":
    main()
