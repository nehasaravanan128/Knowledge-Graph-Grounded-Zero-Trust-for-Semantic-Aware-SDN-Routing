"""Offline comparison of GNN designs on the recorded live traffic, focused on guilt by association.

    ~/kgzt-venv/bin/python compare_gnn_variants.py

victim false-alarm rate = share of LEGITIMATE flows to a destination that is under attack in the
same window that get scored as attacks (what blocked office users during the live runs).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from gnn import GNNTrust
from train_live_gnn import GRAPH, HERE, META, snapshots

VARIANTS = {"A: current (uses destination node)": dict(use_dst=True, mp="all"),
            "B: source-centric head": dict(use_dst=False, mp="all"),
            "C: source-centric, NIC-only message passing": dict(use_dst=False, mp="nic")}

files = sorted((HERE / "output").glob("collected_flows_*.csv"))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
cols = [c for c in df.columns if c not in META and c not in GRAPH]
graphs = snapshots(df, cols)
blocks = np.array([int((g.t - graphs[0].t) // 30) for g in graphs])
rows = {}
for name, kw in VARIANTS.items():
    y, p, v = [], [], []
    for tr, te in GroupKFold(5).split(graphs, groups=blocks):
        model = GNNTrust(epochs=40, **kw).fit([graphs[i] for i in tr])
        for i in te:
            m = graphs[i].flow_mask.numpy()
            y.append(graphs[i].y.numpy()[m]); p.append(model.predict(graphs[i])[m])
            v.append(graphs[i].victim.numpy()[m])
    y, p, v = np.concatenate(y), np.concatenate(p) >= 0.5, np.concatenate(v)
    rows[name] = {"f1": f1_score(y, p), "recall": p[y == 1].mean(), "false_alarm_all": p[y == 0].mean(),
                  "false_alarm_victim_flows": p[v].mean(), "victim_flows": int(v.sum())}
    print(name, {k: round(float(x), 3) for k, x in rows[name].items()}, flush=True)
pd.DataFrame(rows).T.round(3).to_csv(HERE / "models" / "gnn_variant_comparison.csv")
