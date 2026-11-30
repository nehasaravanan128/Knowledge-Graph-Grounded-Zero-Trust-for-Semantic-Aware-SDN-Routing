"""Learned trust model for Layer 3 (replaces the label-anchored rule score).

The old calculate_trust_score() started every flow at 0.9 if its ground-truth Label was
"Normal" and 0.3 otherwise. That is label leakage: the score already knows the answer, so
nothing is learned and the evaluation numbers are meaningless.

This module learns trust from the flow's behaviour and from the Knowledge Graph instead:

  1. Flow features    - the Layer 1 signals (flags, rates, IAT, window sizes, direction ...)
  2. Graph features   - for the source and destination node of each flow edge:
                          hop 1: mean of that device's outgoing / incoming flow features,
                                 out/in degree, fan-out (unique peers, unique ports)
                          hop 2: mean of the hop-1 vectors of its neighbours
                        This is the message-passing step of a GNN (GraphSAGE mean
                        aggregation, precomputed as in SGC / SIGN), so the network
                        sees each flow in the context of the devices around it.
  3. A neural network (MLP) trained on [flow || src node || dst node] predicts
     P(attack); trust_score = 1 - P(attack).

The Label column is used ONLY as the training target, never as an input. Every flow's trust
score is produced out-of-fold (by a model that never saw that flow during training), so the
scores fed into Layers 4-6 are honest.

    python trust_model.py            # trains, evaluates, writes results/ (metrics + plots)
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from identity import assign_device_ids

SEED = 42

# Layer 1 numeric signals. Src/Dst IP, ports and Label are deliberately NOT here.
NUMERIC = ["Flow Duration", "Flow Byts/s", "Flow Pkts/s", "Tot Fwd Pkts", "Tot Bwd Pkts",
           "TotLen Fwd Pkts", "Flow IAT Std", "Idle Mean", "Fwd Pkt Len Std", "Pkt Len Std",
           "SYN Flag Cnt", "RST Flag Cnt", "URG Flag Cnt", "PSH Flag Cnt", "FIN Flag Cnt",
           "Init Fwd Win Byts", "Init Bwd Win Byts", "Fwd Act Data Pkts"]
SERVICE_PORTS = {"web": [80, 443, 8080], "remote": [22, 23, 3389], "file": [21, 445],
                 "db": [3306, 5432, 1433], "email": [25, 110, 143], "dns": [53]}


def is_attack(labels):
    return (labels.astype(str).str.strip().str.lower() != "normal").astype(int).to_numpy()


def flow_features(df):
    """Per-flow feature matrix (one row per flow / graph edge)."""
    X = pd.DataFrame(index=df.index)
    for c in NUMERIC:
        v = pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy(float)
        X[c] = np.sign(v) * np.log1p(np.abs(v))          # heavy-tailed counts -> log scale
    fwd = df["Tot Fwd Pkts"].clip(lower=1)
    X["bwd_fwd_ratio"] = df["Tot Bwd Pkts"] / fwd
    X["act_data_ratio"] = df["Fwd Act Data Pkts"] / fwd
    X["zero_bwd"] = (df["Tot Bwd Pkts"] == 0).astype(float)
    for proto, num in [("tcp", 6), ("udp", 17), ("icmp", 1)]:
        X[f"proto_{proto}"] = (df["Protocol"] == num).astype(float)
    port = df["Dst Port"].astype(int)
    for name, ports in SERVICE_PORTS.items():
        X[f"svc_{name}"] = port.isin(ports).astype(float)
    X["svc_other"] = 1.0 - X[[f"svc_{n}" for n in SERVICE_PORTS]].sum(axis=1)
    X["src_internal"] = df["Src IP"].astype(str).str.startswith("192.168.").astype(float)
    X["dst_internal"] = df["Dst IP"].astype(str).str.startswith("192.168.").astype(float)
    return X


def graph_features(df, Xf):
    """Two hops of mean-aggregation message passing over the flow graph (features only).

    Nodes are devices (IP + lease session, see identity.py) when those columns exist, so a
    new holder of a reassigned IP does not inherit the previous holder's neighbourhood."""
    key = "Device" if "Src Device" in df else "IP"
    src, dst = df[f"Src {key}"].to_numpy(), df[f"Dst {key}"].to_numpy()
    feats = Xf.add_prefix("m_")

    out_mean = feats.groupby(src).mean().add_prefix("out_")
    in_mean = feats.groupby(dst).mean().add_prefix("in_")
    out_stats = pd.DataFrame({
        "out_deg": pd.Series(src).value_counts(),
        "out_peers": pd.Series(dst).groupby(src).nunique(),
        "out_ports": df["Dst Port"].groupby(src).nunique(),
    })
    in_stats = pd.DataFrame({
        "in_deg": pd.Series(dst).value_counts(),
        "in_peers": pd.Series(src).groupby(dst).nunique(),
    })
    nodes = pd.Index(np.union1d(src, dst))
    h1 = pd.concat([out_mean, in_mean, out_stats, in_stats], axis=1).reindex(nodes).fillna(0)
    for c in ["out_deg", "out_peers", "out_ports", "in_deg", "in_peers"]:
        h1[c] = np.log1p(h1[c])

    # hop 2: each node receives the mean hop-1 vector of its (undirected) neighbours
    pairs = pd.DataFrame({"a": np.r_[src, dst], "b": np.r_[dst, src]}).drop_duplicates()
    h2 = h1.loc[pairs["b"]].set_axis(pairs["a"].to_numpy()).groupby(level=0).mean()
    h2 = h2.reindex(nodes).fillna(0).add_prefix("nb_")
    H = pd.concat([h1, h2], axis=1)

    S = H.loc[src].add_prefix("src_").set_axis(df.index)
    D = H.loc[dst].add_prefix("dst_").set_axis(df.index)
    return pd.concat([S, D], axis=1)


def build_features(df, use_graph=True):
    Xf = flow_features(df)
    return pd.concat([Xf, graph_features(df, Xf)], axis=1) if use_graph else Xf


def make_model():
    return make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(64, 32), alpha=1e-3, batch_size=128, learning_rate_init=1e-3,
        max_iter=200, early_stopping=True, n_iter_no_change=15, random_state=SEED))


def out_of_fold_proba(X, y, groups=None, n_splits=5):
    """P(attack) for every flow, each predicted by a model trained without that flow."""
    splitter = (GroupKFold(n_splits=n_splits) if groups is not None
                else StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED))
    p = np.zeros(len(y))
    for tr, te in splitter.split(X, y, groups):
        m = make_model().fit(X.iloc[tr], y[tr])
        p[te] = m.predict_proba(X.iloc[te])[:, 1]
    return p


def learned_trust_scores(df):
    """Trust score in [0, 1] for each row of df (out-of-fold, graph-aware). Used by Layer 3."""
    y = is_attack(df["Label"])
    p_attack = out_of_fold_proba(build_features(df, use_graph=True), y)
    return np.round(1.0 - p_attack, 3)


def rule_trust_score(row):
    """The original penalty rules WITHOUT the label base: every flow starts at 0.9."""
    s = 0.9
    s -= 0.15 * (row["SYN Flag Cnt"] > 5) + 0.15 * (row["Flow Pkts/s"] > 10000)
    s -= 0.10 * (row["RST Flag Cnt"] > 5) + 0.10 * (row["URG Flag Cnt"] > 0)
    s -= 0.10 * (row["Tot Bwd Pkts"] == 0) + 0.10 * (row["Flow Byts/s"] > 1e6)
    s -= 0.05 * (row["Flow Duration"] < 1000 and row["TotLen Fwd Pkts"] > 10000)
    s -= 0.05 * (row["Flow IAT Std"] < 10) + 0.05 * (row["Idle Mean"] < 100)
    s -= 0.05 * (row["Fwd Pkt Len Std"] == 0 and row["Tot Fwd Pkts"] > 10)
    s -= 0.05 * (row["Pkt Len Std"] == 0 and row["Tot Fwd Pkts"] > 10)
    s -= 0.05 * (row["Init Fwd Win Byts"] <= 0) + 0.05 * (row["Init Bwd Win Byts"] <= 0)
    s -= 0.05 * (row["Tot Fwd Pkts"] > 10 and row["Fwd Act Data Pkts"] / row["Tot Fwd Pkts"] < 0.1)
    s -= 0.05 * (row["PSH Flag Cnt"] > 100) + 0.05 * (row["FIN Flag Cnt"] > 10)
    return float(np.clip(s, 0, 1))


def metrics(y, p_attack, threshold=0.5):
    pred = (p_attack >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, p_attack)}


def load_insdn(data_dir="demo_data"):
    d = Path(data_dir)
    df = pd.concat([pd.read_csv(d / "Normal_data.csv"), pd.read_csv(d / "OVS.csv"),
                    pd.read_csv(d / "metasploitable-2.csv")], ignore_index=True)
    df.columns = df.columns.str.strip()
    df["Label"] = df["Label"].astype(str).str.strip()
    # InSDN mixes "5/2/2020 13:58" and "25/12/2019 05:20:05 PM"; both are day-first
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="mixed", dayfirst=True, errors="coerce")
    return df[["Src IP", "Dst IP", "Dst Port", "Protocol", "Timestamp", "Label"] + NUMERIC].dropna()


def chronological_metrics(df, X, y, train_frac=0.7):
    """Train on the earliest 70% of flows, test on the latest 30% (how a deployed system is used)."""
    order = np.argsort(df["Timestamp"].to_numpy(), kind="stable")
    cut = int(len(order) * train_frac)
    tr, te = order[:cut], order[cut:]
    p = make_model().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return metrics(y[te], p)


def held_out_host_report(df, X, y, n_splits=5):
    """Hold out whole source devices. Reports, per fold, how many of the unseen device's
    attacks are caught and how many of its normal flows are falsely flagged."""
    rows = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, df["Src IP"]):
        pred = make_model().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        yt = y[te]
        rows.append({"largest held-out host": df["Src IP"].iloc[te].value_counts().index[0],
                     "attacks": int(yt.sum()),
                     "attack_recall": pred[yt == 1].mean() if yt.any() else np.nan,
                     "normals": int((yt == 0).sum()),
                     "false_alarm_rate": pred[yt == 0].mean() if (yt == 0).any() else np.nan})
    return pd.DataFrame(rows).round(3)


def main(data_dir="demo_data", out_dir="results", n=5000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    df = assign_device_ids(load_insdn(data_dir))   # lease sessions found on the full timeline
    df = df.sample(n=min(n, len(df)), random_state=SEED).reset_index(drop=True)
    y = is_attack(df["Label"])
    print(f"{len(df)} flows, {y.mean():.1%} attack")

    X_flow = build_features(df, use_graph=False)
    X_graph = build_features(df, use_graph=True)
    print(f"features: flow-only {X_flow.shape[1]}, flow+graph {X_graph.shape[1]}")

    # Old (leaky) rule score: label base 0.9/0.3 - reproduced only to show why it can't be trusted
    leaky = np.where(y == 0, 0.9, 0.3) - (0.9 - df.apply(rule_trust_score, axis=1).to_numpy())
    rules = df.apply(rule_trust_score, axis=1).to_numpy()

    results, oof = {}, {}
    results["Rule-based + label base (mid-review, LEAKY)"] = metrics(y, 1 - np.clip(leaky, 0, 1), 0.3)
    results["Rule-based, no label (static baseline)"] = metrics(y, 1 - rules, 0.3)
    for name, X in [("Flat MLP (flow features only)", X_flow), ("Graph MLP / GNN (flow + 2-hop KG)", X_graph)]:
        oof[name] = out_of_fold_proba(X, y)
        results[name] = metrics(y, oof[name])
    for name, X in [("Flat MLP", X_flow), ("Graph MLP / GNN", X_graph)]:
        results[name + " - chronological split (train past, test future)"] = \
            chronological_metrics(df, X, y)

    table = pd.DataFrame(results).T.round(3)
    print("\n" + table.to_string())
    table.to_csv(out / "model_comparison.csv")

    # Cold-start check: devices never seen in training. Pooling scores from different fold
    # models into one AUC is misleading here (some folds hold a single all-attack host), so
    # this is reported per fold instead.
    for name, X in [("Flat MLP", X_flow), ("Graph MLP / GNN", X_graph)]:
        hosts = held_out_host_report(df, X, y)
        print(f"\n{name} on UNSEEN source devices (one row per fold):")
        print(hosts.to_string(index=False))
        hosts.to_csv(out / f"unseen_devices_{name.split()[0].lower()}.csv", index=False)

    # per attack type: what fraction of each label did each model catch?
    per = pd.DataFrame({"flows": df["Label"].value_counts()})
    per["rules_caught"] = pd.Series(rules < 0.7, index=df.index).groupby(df["Label"]).mean()
    for name in oof:
        per[name.split(" (")[0] + "_caught"] = pd.Series(oof[name] >= 0.5).groupby(df["Label"]).mean()
    per = per.round(3)
    print("\nFraction flagged as attack, per label (for Normal this is the false-positive rate):")
    print(per.to_string())
    per.to_csv(out / "per_label_detection.csv")

    # final model on all data, plus learning curve to show it actually learns
    final = make_model().fit(X_graph, y)
    mlp = final[-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(mlp.loss_curve_, label="training loss")
    ax[0].set(xlabel="epoch", ylabel="log-loss", title="GNN trust model: training loss")
    ax2 = ax[0].twinx()
    ax2.plot(mlp.validation_scores_, color="tab:orange", label="validation accuracy")
    ax2.set_ylabel("validation accuracy")
    ax[0].legend(loc="upper center"); ax2.legend(loc="center right")
    trust = 1 - oof["Graph MLP / GNN (flow + 2-hop KG)"]
    ax[1].hist([trust[y == 0], trust[y == 1]], bins=25, label=["Normal", "Attack"], stacked=True)
    ax[1].axvline(0.7, ls="--", c="k"); ax[1].axvline(0.4, ls="--", c="k")
    ax[1].set(xlabel="learned trust score (out-of-fold)", ylabel="flows", title="Trust score by class")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out / "learning_curve_and_trust.png", dpi=130)
    joblib.dump({"model": final, "columns": list(X_graph.columns)}, out / "trust_model.joblib")
    print(f"\nepochs trained: {mlp.n_iter_}, final training loss {mlp.loss_curve_[-1]:.4f}")
    print(f"saved {out/'model_comparison.csv'}, {out/'per_label_detection.csv'}, "
          f"{out/'learning_curve_and_trust.png'}, {out/'trust_model.joblib'}")


if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "demo_data"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "results"
    main(data_dir, out_dir, n)
