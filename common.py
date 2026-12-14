"""Shared helpers: DB access, SQL for the 4 strategies, query features, metrics."""
import os, re, json, math, time
import numpy as np

STRATS = ["LEX", "VEC", "HYB_RRF", "HYB_W"]
STOP = set("a an the of and or to in on for with is are was were be by as at from that this it its "
           "how what why when which who do does can i you we they he she not no".split())
CU = float(os.environ.get("CU_SIZE", "0.25"))          # compute units active (set to what Neon shows)
PRICE_PER_CU_HOUR = float(os.environ.get("PRICE_CU_HOUR", "0.106"))  # check neon.com/pricing

# ---------------------------------------------------------------- DB
def get_conn(register=True):
    import psycopg
    conn = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)
    if register:
        from pgvector.psycopg import register_vector
        register_vector(conn)
    return conn

def safe_table(name):
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise ValueError("table name must match [a-z0-9_]+")
    return name

# ---------------------------------------------------------------- text
def tokens(q):
    return re.findall(r"[a-z0-9]+", q.lower())

def lex_query(q):
    t = [w for w in dict.fromkeys(tokens(q)) if w not in STOP] or list(dict.fromkeys(tokens(q)))
    return " | ".join(t) if t else "empty"

# ---------------------------------------------------------------- SQL (see paper Appendix A)
# Lexical path = BM25 through the lakebase_bm25 index (Neon lakebase_text extension) on the tsvector column.
# `<@>` returns the NEGATIVE BM25 score, so ORDER BY score ascending = most relevant first.
def build_sql(strat, tbl, flt=None):
    w = f"WHERE {flt}" if flt else ""
    bm = f"tsv <@> to_bm25query(to_tsvector('english', %s), '{tbl}_bm25')"
    if strat == "LEX":
        return f"SELECT id, {bm} AS score FROM {tbl} {w} ORDER BY score LIMIT 10"
    if strat == "VEC":
        return f"SELECT id FROM {tbl} {w} ORDER BY emb <=> %s::vector LIMIT 10"
    if strat == "HYB_RRF":
        return (f"WITH lex AS (SELECT id, row_number() OVER (ORDER BY s) AS r FROM "
                f"(SELECT id, {bm} AS s FROM {tbl} {w} ORDER BY s LIMIT 100) l), "
                f"vec AS (SELECT id, row_number() OVER (ORDER BY emb <=> %s::vector) AS r "
                f"FROM {tbl} {w} ORDER BY emb <=> %s::vector LIMIT 100) "
                f"SELECT id FROM lex FULL OUTER JOIN vec USING (id) "
                f"ORDER BY coalesce(1.0/(60+lex.r),0) + coalesce(1.0/(60+vec.r),0) DESC LIMIT 10")
    if strat == "HYB_W":
        return (f"WITH lex AS (SELECT id, {bm} AS s FROM {tbl} {w} ORDER BY s LIMIT 100), "
                f"vec AS (SELECT id, 1-(emb <=> %s::vector) AS s FROM {tbl} {w} "
                f"ORDER BY emb <=> %s::vector LIMIT 100), "
                f"ln AS (SELECT id, coalesce((max(s) OVER() - s)/NULLIF(max(s) OVER()-min(s) OVER(),0),1.0) AS n FROM lex), "
                f"vn AS (SELECT id, coalesce((s-min(s) OVER())/NULLIF(max(s) OVER()-min(s) OVER(),0),1.0) AS n FROM vec) "
                f"SELECT id FROM ln FULL OUTER JOIN vn USING (id) "
                f"ORDER BY %s*coalesce(ln.n,0) + (1-%s)*coalesce(vn.n,0) DESC LIMIT 10")
    raise ValueError(strat)

def build_params(strat, qtext, qvec, alpha=0.5):
    return {"LEX": (qtext,), "VEC": (qvec,), "HYB_RRF": (qtext, qvec, qvec),
            "HYB_W": (qtext, qvec, qvec, alpha, alpha)}[strat]

def run_query(conn, strat, tbl, qtext, qvec, flt=None, alpha=0.5):
    """Returns (ids, db_ms). Query embedding time is added by the caller."""
    sql, params = build_sql(strat, tbl, flt), build_params(strat, qtext, qvec, alpha)
    t0 = time.perf_counter()
    with conn.cursor() as cur:
        cur.execute(sql, params)
        ids = [r[0] for r in cur.fetchall()]
    return ids, (time.perf_counter() - t0) * 1000.0

def server_ms(conn, strat, tbl, qtext, qvec, flt=None, alpha=0.5):
    """Server-side planning + execution time (ms) from EXPLAIN ANALYZE.
    Excludes network and the client-side query embedding. Returns nan if it fails."""
    import psycopg
    sql = "EXPLAIN (ANALYZE, TIMING OFF, FORMAT JSON) " + build_sql(strat, tbl, flt)
    try:
        with psycopg.ClientCursor(conn) as cur:
            cur.execute(sql, build_params(strat, qtext, qvec, alpha))
            plan = cur.fetchone()[0]
        if isinstance(plan, str):
            plan = json.loads(plan)
        return float(plan[0]["Planning Time"]) + float(plan[0]["Execution Time"])
    except Exception as e:
        print("server_ms failed:", repr(e)[:120])
        return float("nan")

def measure_rtt(conn, n=100):
    """Median round-trip time (ms) of SELECT 1: the network floor of every client-side latency."""
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); conn.execute("SELECT 1").fetchone(); ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))

# ---------------------------------------------------------------- features (no DB call needed)
FEATS = ["ntok", "digit_share", "upper_share", "stop_share", "quoted", "qword", "mean_idf", "max_idf"]
QWORDS = {"what", "why", "how", "when", "who", "which", "where", "is", "are", "can", "does", "do"}

def query_features(q, idf, default_idf):
    tk = tokens(q)
    n = max(len(tk), 1)
    idfs = [idf.get(t, default_idf) for t in tk] or [0.0]
    letters = [ch for ch in q if ch.isalpha()]
    return [len(tk),
            sum(ch.isdigit() for ch in q) / max(len(q), 1),
            sum(ch.isupper() for ch in letters) / max(len(letters), 1),
            sum(t in STOP for t in tk) / n,
            1.0 if '"' in q else 0.0,
            1.0 if tk and tk[0] in QWORDS else 0.0,
            float(np.mean(idfs)), float(np.max(idfs))]

# ---------------------------------------------------------------- metrics
def ndcg_at_k(ranked, qrel, k=10):
    gains = [qrel.get(d, 0) for d in ranked[:k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(qrel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0

def recall_at_k(ranked, qrel, k=10):
    rel = {d for d, g in qrel.items() if g > 0}
    return len(rel & set(ranked[:k])) / len(rel) if rel else 0.0

def cost_per_1k(busy_seconds_per_query):
    """Estimated dollars per 1,000 queries from compute-seconds per query (estimate, not an invoice)."""
    return busy_seconds_per_query * 1000 * CU / 3600 * PRICE_PER_CU_HOUR

def load_split(table):
    d = os.path.join("data", table)
    queries = json.load(open(os.path.join(d, "queries.json")))
    qrels = json.load(open(os.path.join(d, "qrels.json")))
    idf = json.load(open(os.path.join(d, "idf.json")))
    return queries, qrels, idf["idf"], idf["default"]
