"""Charts for the conference paper, drawn from the saved result files (no numbers typed by hand).
Labels avoid hyphens, and there are no in-figure titles: the IEEE captions carry them.

    python make_paper_figures.py        -> figures/*.pdf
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
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.axisbelow": True, "legend.fontsize": 8})

# Fig. 3: InSDN F1 by model, random split vs trained on past / tested on future (column width)
g = pd.read_csv(CN / "prototype_demo/results_insdn_5k/gnn_comparison.csv", index_col=0)
models = ["MLP\n(flow only)", "MLP +\ngraph features", "GNN\n(GraphSAGE)"]
random_f1 = [g.loc["MLP, flow features only", "f1"], g.loc["MLP + hand-made graph features", "f1"],
             g.loc["GNN (GraphSAGE)", "f1"]]
future_f1 = [g.loc["MLP, flow only - past->future", "f1"], g.loc["MLP + graph feats - past->future", "f1"],
             g.loc["GNN - past->future", "f1"]]
fig, ax = plt.subplots(figsize=(3.5, 2.5))
x = range(len(models))
b1 = ax.bar([i - 0.2 for i in x], random_f1, 0.38, color=GREY, label="Random split (5 folds)")
b2 = ax.bar([i + 0.2 for i in x], future_f1, 0.38, color=BLUE, label="Trained on past, tested on future")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.3f}",
                ha="center", va="bottom", fontsize=7)
ax.set_xticks(list(x), models)
ax.set_ylim(0.75, 1.04)
ax.set_ylabel("F1 score (attack class)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=1, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "insdn_f1.pdf")

# Fig. 4: live ablation, mean with min to max over 3 runs (full width)
r = pd.read_csv(CN / "live_demo/output/ablation_runs.csv")
order = ["No security", "Rules only", "Learned, flow only", "Learned + KG", "Full system", "GNN only", "GNN + rules"]
labels = ["No\nsecurity", "Rules\nonly", "MLP\nflow only", "MLP +\nKG", "Full\nsystem", "GNN\nonly", "GNN +\nrules"]
colors = [GREY, RED, BLUE, BLUE, BLUE, ORANGE, ORANGE]
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4))
for ax, col, ylabel, tag in [
        (axes[0], "brute force getting through (of 5)", "Attempts getting through (of 5)", "(a)"),
        (axes[1], "legitimate flows blocked", "Legitimate flows blocked per run", "(b)")]:
    stats = r.groupby("configuration")[col].agg(["mean", "min", "max"]).reindex(order)
    err = [stats["mean"] - stats["min"], stats["max"] - stats["mean"]]
    bars = ax.bar(labels, stats["mean"], color=colors, yerr=err, capsize=3, ecolor="#444")
    top = stats["max"].max()
    for b, v, hi in zip(bars, stats["mean"], stats["max"]):
        ax.text(b.get_x() + b.get_width() / 2, hi + top * 0.03, f"{v:.1f}".rstrip("0").rstrip("."),
                ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.set_ylim(0, top * 1.18)
    ax.set_ylabel(ylabel)
    ax.text(0.01, 0.97, tag, transform=ax.transAxes, va="top", fontweight="bold")
    ax.tick_params(axis="x", labelsize=7.5)
fig.tight_layout()
fig.savefig(OUT / "live_ablation.pdf")
print("figures written to", OUT)
