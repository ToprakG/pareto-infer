"""Render the README figures from the published trial measurements (requires matplotlib)."""
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

out = Path(__file__).resolve().parents[1] / "benchmarks/gemma-4-31b"
data = json.loads((out / "results.json").read_text())
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b5c4cf", "text.color": "#192a38", "axes.labelcolor": "#35495a",
                     "font.size": 11, "svg.fonttype": "none", "svg.hashsalt": "pareto-infer"})
green = "#087b60"
base = mean(data["baseline"])
fig, ax = plt.subplots(figsize=(11, 4.9), layout="constrained")
ax.axhline(base, ls="--", color="#6773a5", label="Baseline mean")
front = [base]
for i, row in enumerate(data["experiments"], 1):
    rates = row["confirm"]
    kept = row["status"] == "kept"
    front.append(mean(rates) if kept else front[-1])
    if row["screen"]:
        ax.scatter(i, row["screen"][0], marker="D", color="#8796a5", s=23, label="Screen" if i == 1 else None)
    if rates:
        ax.scatter([i]*len(rates), rates, color=green if kept else "#9db5c5", s=26, zorder=3,
                   label="Confirmation trials" if i == 1 else None)
    if row["status"] in {"failed_quality", "foul", "crash"}:
        ax.scatter(i, 0.06, transform=ax.get_xaxis_transform(), marker="x", color="#be5545",
                   label="Rejected / quality failure" if i == 7 else None)
ax.step(range(len(front)), front, where="post", color=green, lw=2.5, label="Retained configuration mean")
for x, label, dy in [(2,"Memory + scheduling", -28),(3,"Mixed prefill",12),(5,"cuBLASLt",10)]:
    ax.annotate(label,(x,front[x]),xytext=(4,dy),textcoords="offset points",fontsize=9,color=green)
ax.set(xlabel="Experiment",ylabel="Output tokens / second",xticks=range(len(front)),ylim=(285,483))
ax.grid(axis="y",alpha=.18)
ax.set_title("Gemma 4 31B   |   313.9 → 453.3 output tokens/s",loc="left",weight="bold",pad=15)
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2,frameon=False,fontsize=9)
fig.savefig(out/"progress.svg",metadata={"Date":None})
plt.close(fig)
fig, ax = plt.subplots(figsize=(9,3.4),layout="constrained")
for i,r in enumerate(data["replay"]):
    b,_,w=r["q_shape"]
    ax.barh(i-.16,r["parent_ms"]*1000,.29,color="#91a7b7",label="Parent" if i==0 else None)
    ax.barh(i+.16,r["candidate_ms"]*1000,.29,color=green,label="Patched" if i==0 else None)
ax.set_yticks(range(4),[f'Batch {r["q_shape"][0]} · width {r["q_shape"][2]}' for r in data["replay"]])
ax.invert_yaxis()
ax.set_xlabel("Median GPU time (µs, lower is better)")
ax.set_title("Replay of the grouped decode attention patch",loc="left",weight="bold")
ax.legend(frameon=False);ax.grid(axis="x",alpha=.18)
fig.savefig(out/"replay.svg",metadata={"Date":None})
