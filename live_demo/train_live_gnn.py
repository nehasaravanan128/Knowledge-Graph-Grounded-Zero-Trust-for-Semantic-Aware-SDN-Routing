"""Train the GNN (gnn.py) on traffic recorded from the live network.

    ~/kgzt-venv/bin/python train_live_gnn.py      # uses every output/collected_flows_*.csv

Every controller poll becomes one graph snapshot: the flows seen in the last 10 seconds
(devices = IPs, plus MAC nodes linked to the IPs they used). The flows scored at that poll are the
ones the network is trained / tested on. Only each flow's own counters are edge features - the
hand-made neighbourhood features (fan-out, IPs per MAC, ...) are left out; the GNN learns them.
Held-out 30-second blocks, as for the MLP.
"""
from pathlib import Path

import numpy as np
import torch
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from gnn import GNNTrust, build_graph
from kgzt_core import WINDOW, model_input
from network_plan import ATTACKER_MACS, INTERNAL_PREFIX
from train_live_model import GRAPH, META

HERE = Path(__file__).parent
internal = lambda name: str(name).startswith(INTERNAL_PREFIX)


def snapshots(df, cols):
    """One graph per poll time: flows in the trailing WINDOW seconds, targets = flows of that poll."""
    feats = pd.DataFrame([model_input(r) for r in df[cols].to_dict("records")])[cols].to_numpy(np.float32)
    y = df["src_mac"].isin(ATTACKER_MACS).astype(int).to_numpy()
    times = np.sort(df["time"].unique())
    t_all = df["time"].to_numpy()
    graphs = []
    for t in times:
        win = np.flatnonzero((t_all > t - WINDOW) & (t_all <= t))
        sub = df.iloc[win]
        g = build_graph(sub["src_ip"].tolist(), sub["dst_ip"].tolist(), feats[win], internal,
                        src_macs=sub["src_mac"].tolist(), y=y[win], mask=t_all[win] == t)
        g.t = float(t)
        # legitimate flows to a destination that is being attacked in this same window
        attacked = set(sub["dst_ip"][y[win] == 1])
        g.victim = torch.tensor([bool(yy == 0 and d in attacked) for yy, d in zip(y[win], sub["dst_ip"])])
        graphs.append(g)
    return graphs


def main():
    files = sorted((HERE / "output").glob("collected_flows_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cols = [c for c in df.columns if c not in META and c not in GRAPH]
    graphs = snapshots(df, cols)
    print(f"{len(df)} flow observations -> {len(graphs)} graph snapshots "
          f"(avg {np.mean([g.n_flow for g in graphs]):.0f} flows each), {len(cols)} edge features")

    blocks = np.array([int((g.t - graphs[0].t) // 30) for g in graphs])
    ys, ps = [], []
    for fold, (tr, te) in enumerate(GroupKFold(5).split(graphs, groups=blocks)):
        model = GNNTrust(epochs=40).fit([graphs[i] for i in tr])
        for i in te:
            m = graphs[i].flow_mask.numpy()
            ys.append(graphs[i].y.numpy()[m])
            ps.append(model.predict(graphs[i])[m])
        print(f"  fold {fold + 1}/5 done")
    y, p = np.concatenate(ys), np.concatenate(ps)
    pred = p >= 0.5
    res = {"precision": precision_score(y, pred), "recall": recall_score(y, pred), "f1": f1_score(y, pred),
           "roc_auc": roc_auc_score(y, p), "false_alarm_rate": pred[y == 0].mean()}
    print("\nGNN, held-out 30 s time blocks:", {k: round(v, 3) for k, v in res.items()})
    pd.DataFrame([res], index=["GNN (GraphSAGE)"]).round(3).to_csv(HERE / "models" / "live_gnn_evaluation.csv")

    final = GNNTrust(epochs=40).fit(graphs, verbose=True)
    final.save(HERE / "models" / "live_trust_gnn.pt", cols)
    print("saved models/live_trust_gnn.pt")


if __name__ == "__main__":
    main()
