"""Turn results/*.csv into paper-ready files: Figure_1 (Pareto) as PDF+PNG and Table 4 as CSV/Markdown.
Figures must be submitted as separate files named Figure_1, Figure_2 ... (journal rule)."""
import argparse, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--table", required=True); ap.add_argument("--tag", default="base")
a = ap.parse_args()
sm = pd.read_csv(f"results/{a.table}_{a.tag}_summary.csv")
par = pd.read_csv(f"results/{a.table}_{a.tag}_pareto.csv")
os.makedirs("paper_outputs", exist_ok=True)

# Table 4
cols = ["method", "ndcg10", "recall10", "p50_ms", "p95_ms", "p99_ms", "cost_per_1k", "p_vs_HYB_RRF_holm"]
t4 = sm[cols].copy()
t4.to_csv(f"paper_outputs/Table4_{a.table}.csv", index=False)
with open(f"paper_outputs/Table4_{a.table}.md", "w") as f:
    f.write(t4.round(4).to_markdown(index=False) if hasattr(t4, "to_markdown") else t4.round(4).to_string(index=False))

# Figure 1: quality against tail latency and against cost
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for _, r in sm.iterrows():
    ax[0].errorbar(r.p95_ms, r.ndcg10, xerr=[[r.p95_ms - r.p95_lo], [r.p95_hi - r.p95_ms]],
                   yerr=[[r.ndcg10 - r.ndcg10_lo], [r.ndcg10_hi - r.ndcg10]], fmt="o", capsize=2, label=r.method)
    ax[1].plot(r.cost_per_1k, r.ndcg10, "o", label=r.method)
p0 = par.sort_values("p95_ms"); p1 = par.sort_values("cost_per_1k")
ax[0].plot(p0.p95_ms, p0.ndcg10, "k--", lw=0.8); ax[1].plot(p1.cost_per_1k, p1.ndcg10, "k--", lw=0.8)
ax[0].set_xlabel("P95 latency (ms)"); ax[1].set_xlabel("Estimated cost per 1,000 queries (USD)")
ax[0].set_ylabel("NDCG@10"); ax[1].set_ylabel("NDCG@10")
ax[0].legend(fontsize=6, loc="best"); fig.tight_layout()
fig.savefig("paper_outputs/Figure_1.pdf"); fig.savefig("paper_outputs/Figure_1.png", dpi=300)
print("wrote paper_outputs/Figure_1.(pdf|png) and Table4_*.csv/.md")
print("Caption suggestion: Fig. 1. NDCG@10 against P95 latency (left) and estimated cost (right) for fixed strategies, "
      "ACQ-RC variants, and the oracle. Dashed line: learned controller for different values of lambda.")
