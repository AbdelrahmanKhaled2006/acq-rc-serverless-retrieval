"""Save the ids of the documents that pass the synthetic filter (cat < pct) so that 03_evaluate.py can
restrict the relevance judgments to them.   Example: python make_filter_ids.py --table docs_nfcorpus --pct 1"""
import argparse, json, os
from common import get_conn, safe_table
ap = argparse.ArgumentParser(); ap.add_argument("--table", required=True); ap.add_argument("--pct", type=int, required=True)
a = ap.parse_args(); tbl = safe_table(a.table)
ids = [r[0] for r in get_conn(register=False).execute(f"SELECT id FROM {tbl} WHERE cat < %s", (a.pct,)).fetchall()]
os.makedirs(os.path.join("data", tbl), exist_ok=True)
json.dump(ids, open(os.path.join("data", tbl, f"filter_{a.pct}_ids.json"), "w"))
print(f"{len(ids)} documents pass the {a.pct}% filter -> data/{tbl}/filter_{a.pct}_ids.json")
