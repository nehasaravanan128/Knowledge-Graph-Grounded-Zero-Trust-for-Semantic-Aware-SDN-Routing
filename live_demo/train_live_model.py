"""Train the Layer 3 trust model on traffic recorded from the live Mininet network.

    ~/kgzt-venv/bin/python train_live_model.py        # uses every output/collected_flows_*.csv

Label = 1 if the flow was started by an attacker host's NIC (network_plan.ATTACKER_MACS).
Identity (IPs, MACs, ports) is NOT a feature: only the flow's counters and its Knowledge-Graph
context. One flow is logged at every poll while it is active, so rows close in time are
correlated; evaluation therefore holds out whole 30-second time blocks, never single rows.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kgzt_core import model_input
from network_plan import ATTACKER_MACS, HOSTS

HERE = Path(__file__).parent
META = ["time", "src_ip", "src_mac", "dst_ip", "dport", "proto"]
GRAPH = ["src_newflows", "src_dports", "src_dsts", "src_pps", "svc_flows", "mac_ips",
         "dst_srcs", "dst_pps"]
NAME_BY_MAC = {mac: name for name, (ip, mac, sw, role) in HOSTS.items()}


def make_model():
    return make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=300, early_stopping=True,
        n_iter_no_change=15, random_state=42))


def fit_balanced(X, y, seed=42):
    """Attack flows outnumber normal ones ~5:1 (floods are many tiny flows). Oversample the
    normal flows so rare-but-legitimate traffic, like an admin's SSH session, is not drowned out."""
    rng = np.random.default_rng(seed)
    normal, attack = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    idx = np.r_[attack, rng.choice(normal, size=max(len(attack), len(normal)), replace=True)]
    return make_model().fit(X.iloc[idx], y[idx])


def evaluate(X, y, groups):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        p[te] = fit_balanced(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    pred = p >= 0.5
    return p, {"precision": precision_score(y, pred), "recall": recall_score(y, pred),
               "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, p),
               "false_alarm_rate": pred[y == 0].mean()}


def main():
    files = sorted((HERE / "output").glob("collected_flows_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    y = df["src_mac"].isin(ATTACKER_MACS).astype(int).to_numpy()
    X = pd.DataFrame([model_input(r) for r in df.drop(columns=META).to_dict("records")])
    groups = ((df["time"] - df["time"].min()) // 30).astype(int)
    print(f"{len(df)} flow observations from {len(files)} run(s), {y.mean():.1%} from attackers")

    results = {}
    _, results["flow features only"] = evaluate(X.drop(columns=GRAPH), y, groups)
    p, results["flow + Knowledge-Graph context"] = evaluate(X, y, groups)
    table = pd.DataFrame(results).T.round(3)
    print("\nheld-out 30 s time blocks:\n" + table.to_string())

    host = df["src_mac"].map(NAME_BY_MAC).fillna("spoofed/unknown")
    per = pd.DataFrame({"host": host, "attack": y, "flagged": p >= 0.5})
    print("\nfraction of each host's flows scored as attack (out-of-fold):")
    print(per.groupby("host").agg(observations=("flagged", "size"), flagged=("flagged", "mean"))
          .round(3).to_string())

    final = fit_balanced(X, y)
    (HERE / "models").mkdir(exist_ok=True)
    joblib.dump({"model": final, "columns": list(X.columns)}, HERE / "models" / "live_trust_model.joblib")
    # same network, flow features only - used by the "no_graph" ablation
    Xf = X.drop(columns=GRAPH)
    joblib.dump({"model": fit_balanced(Xf, y), "columns": list(Xf.columns)},
                HERE / "models" / "live_trust_model_flow.joblib")
    table.to_csv(HERE / "models" / "live_model_evaluation.csv")
    print("\nsaved models/live_trust_model.joblib - restart the controller to use it")


if __name__ == "__main__":
    main()
