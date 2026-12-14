"""Offline self-test with SYNTHETIC data (no database needed). Checks that 03_evaluate.py runs end to end.
The numbers it prints are meaningless; they only prove the pipeline works."""
import csv, json, os, random, math, subprocess, sys
random.seed(0)
tbl = "docs_selftest"; d = f"data/{tbl}"; os.makedirs(d, exist_ok=True); os.makedirs("results", exist_ok=True)
words = [f"w{i}" for i in range(300)]
queries, qrels = {}, {}
for i in range(120):
    q = " ".join(random.choices(words, k=random.randint(2, 14)))
    queries[str(i)] = q; qrels[str(i)] = {f"d{random.randint(0, 50)}": random.randint(1, 2) for _ in range(2)}
json.dump(queries, open(f"{d}/queries.json", "w")); json.dump(qrels, open(f"{d}/qrels.json", "w"))
json.dump({"idf": {w: random.uniform(1, 8) for w in words}, "default": 9.0}, open(f"{d}/idf.json", "w"))
variants = [("LEX", ""), ("VEC", ""), ("HYB_RRF", ""), ("HYB_W", "0.3"), ("HYB_W", "0.5"), ("HYB_W", "0.7")]
base = {"LEX": 8, "VEC": 20, "HYB_RRF": 30, "HYB_W": 32}
with open(f"results/{tbl}_base_runs.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["rep", "qid", "strat", "alpha", "ids", "db_ms", "embed_ms", "total_ms", "server_ms"])
    for rep in range(3):
        for q in queries:
            gold = list(qrels[q])
            for s, al in variants:
                p_hit = {"LEX": .4, "VEC": .5, "HYB_RRF": .6, "HYB_W": .58}[s]
                ids = [g for g in gold if random.random() < p_hit] + [f"d{random.randint(60, 99)}" for _ in range(8)]
                random.shuffle(ids); lat = random.lognormvariate(math.log(base[s]), .3)
                w.writerow([rep, q, s, al, " ".join(ids), f"{lat:.2f}", "0", f"{lat:.2f}", f"{lat*0.6:.2f}"])
r = subprocess.run([sys.executable, "03_evaluate.py", "--table", tbl, "--sweep", "0", "0.1"], capture_output=True, text=True)
print(r.stdout[-2500:]); print(r.stderr[-1500:]); sys.exit(r.returncode)
