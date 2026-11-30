"""Evaluate the real GNN (live_demo/gnn.py, GraphSAGE edge classifier) on InSDN, next to the
earlier MLP models, with the same three tests.

    ~/kgzt-venv/bin/python gnn_insdn.py ../insdn_data          (run inside WSL)

The GNN sees only each flow's own features plus the graph structure (devices = IP + lease
session); it gets none of the hand-made neighbourhood features the MLP models used.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "live_demo"))
from gnn import GNNTrust, build_graph  # noqa: E402
from identity import assign_device_ids  # noqa: E402
from trust_model import (SEED, build_features, chronological_metrics, flow_features,  # noqa: E402
                         held_out_host_report, is_attack, load_insdn, metrics, out_of_fold_proba)

warnings.filterwarnings("ignore")
internal = lambda name: str(name).startswith("192.168.")


def graph(df, Xf, mask=None, y=None):
    return build_graph(df["Src Device"].tolist(), df["Dst Device"].tolist(), Xf.to_numpy(np.float32),
                       internal, y=y, mask=mask)


def gnn_random_folds(df, Xf, y):
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xf, y):
        mask = np.zeros(len(y), bool)
        mask[tr] = True
        model = GNNTrust().fit([graph(df, Xf, mask, y)])   # transductive: structure of all flows,
        p[te] = model.predict(graph(df, Xf))[te]          # labels only of the training flows
    return p


def gnn_train_then_score(df, Xf, y, tr, te):
    """Inductive: train on a graph of the training flows only, then score the test flows inside
    the full graph (what a deployed controller would see)."""
    sub = df.iloc[tr]
    model = GNNTrust().fit([graph(sub, Xf.iloc[tr], y=y[tr])])
    return model.predict(graph(df, Xf))[te]


def main(data_dir):
    df = assign_device_ids(load_insdn(data_dir))
    df = df.sample(n=5000, random_state=SEED).reset_index(drop=True)
    y = is_attack(df["Label"])
    Xf = flow_features(df)
    Xg = build_features(df, use_graph=True)
    print(f"{len(df)} flows, {y.mean():.1%} attack | GNN graph: "
          f"{pd.concat([df['Src Device'], df['Dst Device']]).nunique()} device nodes, {len(df)} flow edges")

    rows = {}
    rows["MLP, flow features only"] = metrics(y, out_of_fold_proba(Xf, y))
    rows["MLP + hand-made graph features"] = metrics(y, out_of_fold_proba(Xg, y))
    rows["GNN (GraphSAGE)"] = metrics(y, gnn_random_folds(df, Xf, y))

    order = np.argsort(df["Timestamp"].to_numpy(), kind="stable")
    cut = int(len(order) * 0.7)
    tr, te = order[:cut], order[cut:]
    rows["MLP, flow only - past->future"] = chronological_metrics(df, Xf, y)
    rows["MLP + graph feats - past->future"] = chronological_metrics(df, Xg, y)
    rows["GNN - past->future"] = metrics(y[te], gnn_train_then_score(df, Xf, y, tr, te))
    table = pd.DataFrame(rows).T.round(3)
    print("\n" + table.to_string())

    hosts = []
    for tr, te in GroupKFold(5).split(Xf, y, df["Src IP"]):
        pred = gnn_train_then_score(df, Xf, y, tr, te) >= 0.5
        yt = y[te]
        hosts.append({"largest held-out host": df["Src IP"].iloc[te].value_counts().index[0],
                      "attacks": int(yt.sum()), "attack_recall": pred[yt == 1].mean() if yt.any() else np.nan,
                      "normals": int((yt == 0).sum()),
                      "false_alarm_rate": pred[yt == 0].mean() if (yt == 0).any() else np.nan})
    hosts = pd.DataFrame(hosts).round(3)
    print("\nGNN on UNSEEN source devices (one row per fold):\n" + hosts.to_string(index=False))
    print("\nMLP + graph features on unseen devices, for comparison:\n" +
          held_out_host_report(df, Xg, y).to_string(index=False))

    out = Path("results_insdn_5k")
    out.mkdir(exist_ok=True)
    table.to_csv(out / "gnn_comparison.csv")
    hosts.to_csv(out / "unseen_devices_gnn.csv", index=False)
    print(f"\nsaved {out/'gnn_comparison.csv'}, {out/'unseen_devices_gnn.csv'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../insdn_data")
