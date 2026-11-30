"""Charts for the report, drawn from the saved result files (no numbers typed by hand).

    python make_figures.py        -> figures/*.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
CN = HERE.parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
BLUE, RED, GREY, ORANGE = "#3333B3", "#E05A55", "#9AA0A6", "#E8A020"
plt.rcParams.update({"font.size": 11, "axes.titleweight": "bold", "axes.titlesize": 12,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})

# ── Figure 4.1: InSDN F1 by model, random split vs past -> future ───────────────────
g = pd.read_csv(CN / "prototype_demo/results_insdn_5k/gnn_comparison.csv", index_col=0)
models = ["MLP (flow only)", "MLP + graph features", "GNN (GraphSAGE)"]
random_f1 = [g.loc["MLP, flow features only", "f1"], g.loc["MLP + hand-made graph features", "f1"],
             g.loc["GNN (GraphSAGE)", "f1"]]
future_f1 = [g.loc["MLP, flow only - past->future", "f1"], g.loc["MLP + graph feats - past->future", "f1"],
             g.loc["GNN - past->future", "f1"]]
fig, ax = plt.subplots(figsize=(7.5, 4.4))
x = range(len(models))
b1 = ax.bar([i - 0.2 for i in x], random_f1, 0.38, color=GREY, label="Random 5-fold split")
b2 = ax.bar([i + 0.2 for i in x], future_f1, 0.38, color=BLUE, label="Train on past, test on future")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.3f}",
                ha="center", va="bottom", fontsize=9)
ax.set_xticks(list(x), models)
ax.set_ylim(0.75, 1.03)
ax.set_ylabel("F1-score (attack class)")
ax.set_title("InSDN: F1 by Model and Evaluation Split (5,000 flows)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "insdn_f1.png", dpi=200)

# ── Figure 4.3: live ablation, mean with min-max over 3 runs ────────────────────────
r = pd.read_csv(CN / "live_demo/output/ablation_runs.csv")
order = ["No security", "Rules only", "Learned, flow only", "Learned + KG", "Full system", "GNN only", "GNN + rules"]
labels = ["No\nsecurity", "Rules\nonly", "MLP\nflow only", "MLP +\nKG", "Full\nsystem", "GNN\nonly", "GNN +\nrules"]
colors = [GREY, RED, BLUE, BLUE, BLUE, ORANGE, ORANGE]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, col, title, ylabel in [
        (axes[0], "brute force getting through (of 5)", "(a) SSH brute-force attempts getting through",
         "Attempts out of 5"),
        (axes[1], "legitimate flows blocked", "(b) Legitimate flows wrongly blocked", "Flows per run")]:
    stats = r.groupby("configuration")[col].agg(["mean", "min", "max"]).reindex(order)
    err = [stats["mean"] - stats["min"], stats["max"] - stats["mean"]]
    bars = ax.bar(labels, stats["mean"], color=colors, yerr=err, capsize=4, ecolor="#444")
    top = stats["max"].max()
    for b, v, hi in zip(bars, stats["mean"], stats["max"]):
        ax.text(b.get_x() + b.get_width() / 2, hi + top * 0.03, f"{v:.1f}".rstrip("0").rstrip("."),
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, top * 1.15)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
fig.suptitle("Live Ablation: Mean of 3 Runs per Configuration (error bars = min-max)", fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "live_ablation.png", dpi=200)
print("figures written to", OUT)
