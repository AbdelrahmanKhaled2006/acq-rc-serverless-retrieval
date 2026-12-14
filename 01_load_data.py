"""Download a BEIR dataset, embed it, load it into Neon, build indexes, save queries/qrels/IDF.

Example:  python 01_load_data.py --dataset scifact --table docs_scifact
          python 01_load_data.py --dataset fiqa --table docs_fiqa_10k --size 10000
          python 01_load_data.py --dataset fiqa --table docs_pool_100k --size 100000 --distractors scidocs,nfcorpus
"""
import argparse, json, math, os, random, re, collections
import numpy as np
from common import get_conn, safe_table, tokens

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"  # verify it still works

def load_beir(name):
    from beir import util
    from beir.datasets.data_loader import GenericDataLoader
    path = util.download_and_unzip(BEIR_URL.format(name), "beir_raw")
    return GenericDataLoader(path).load(split="test")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--size", type=int, default=0, help="0 = whole corpus")
    ap.add_argument("--distractors", default="", help="comma list of other BEIR datasets used only to fill the pool")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hnsw-m", type=int, default=16)
    ap.add_argument("--hnsw-efc", type=int, default=64)
    a = ap.parse_args()
    tbl = safe_table(a.table)
    rnd = random.Random(a.seed)

    corpus, queries, qrels = load_beir(a.dataset)
    rel_ids = {d for q in qrels.values() for d, g in q.items() if g > 0}
    docs = [(d, c.get("title", ""), c.get("text", "")) for d, c in corpus.items()]
    if a.size and a.size < len(docs):               # keep every relevant doc, sample the rest
        must = [x for x in docs if x[0] in rel_ids]
        rest = [x for x in docs if x[0] not in rel_ids]
        rnd.shuffle(rest)
        docs = must + rest[: max(a.size - len(must), 0)]
    if a.distractors and a.size and len(docs) < a.size:
        extra = []
        for dn in [x for x in a.distractors.split(",") if x]:
            c2, _, _ = load_beir(dn)
            extra += [(f"x_{dn}_{d}", c.get("title", ""), c.get("text", "")) for d, c in c2.items()]
        rnd.shuffle(extra)
        docs += extra[: a.size - len(docs)]
    print(f"{len(docs)} documents -> {tbl}")
    est_mb = len(docs) * 384 * 4 / 1e6
    print(f"vector payload alone ~ {est_mb:.0f} MB (indexes add more; free plan = 1 GB total)")

    # keep only queries that have judgments
    qids = [q for q in queries if q in qrels and any(g > 0 for g in qrels[q].values())]
    json.dump({q: queries[q] for q in qids}, open(_p(tbl, "queries.json"), "w"))
    json.dump({q: {d: int(g) for d, g in qrels[q].items()} for q in qids}, open(_p(tbl, "qrels.json"), "w"))

    # IDF table for the controller features
    df = collections.Counter()
    for _, t, b in docs:
        df.update(set(tokens(t + " " + b)))
    N = len(docs)
    idf = {w: math.log((N + 1) / (c + 0.5)) for w, c in df.items() if c >= 2}
    json.dump({"idf": idf, "default": math.log((N + 1) / 0.5)}, open(_p(tbl, "idf.json"), "w"))

    # embeddings
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    texts = [(t + " " + b).strip() for _, t, b in docs]
    emb = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True).astype(np.float32)

    # database
    boot = get_conn(register=False)
    boot.execute("CREATE EXTENSION IF NOT EXISTS vector")
    boot.close()
    conn = get_conn()
    conn.execute(f"DROP TABLE IF EXISTS {tbl}")
    conn.execute(f"""CREATE TABLE {tbl} (
        id text PRIMARY KEY, title text, body text, emb vector(384), cat smallint,
        tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(title,'') || ' ' || coalesce(body,''))) STORED)""")
    with conn.cursor() as cur:
        with cur.copy(f"COPY {tbl} (id, title, body, emb, cat) FROM STDIN WITH (FORMAT BINARY)") as cp:
            cp.set_types(["text", "text", "text", "vector", "int2"])
            for (d, t, b), v in zip(docs, emb):
                cp.write_row((d, t, b, v, rnd.randrange(100)))   # cat: synthetic attribute, uniform 0..99
    conn.execute(f"CREATE INDEX {tbl}_hnsw ON {tbl} USING hnsw (emb vector_cosine_ops) "
                 f"WITH (m = {a.hnsw_m}, ef_construction = {a.hnsw_efc})")
    conn.execute("CREATE EXTENSION IF NOT EXISTS lakebase_text")
    conn.execute(f"CREATE INDEX {tbl}_bm25 ON {tbl} USING lakebase_bm25 (tsv) WITH (default_limit = 100)")
    conn.execute(f"VACUUM {tbl}")      # lets the BM25 index finish its corpus statistics
    conn.execute(f"ANALYZE {tbl}")
    size = conn.execute("SELECT pg_total_relation_size(%s)", (tbl,)).fetchone()[0] / 1e6
    total = conn.execute("SELECT pg_database_size(current_database())").fetchone()[0] / 1e6
    print(f"table+indexes: {size:.0f} MB, whole database: {total:.0f} MB  <- write these in the paper (Section 4.2)")

def _p(tbl, name):
    d = os.path.join("data", tbl)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)

if __name__ == "__main__":
    main()
