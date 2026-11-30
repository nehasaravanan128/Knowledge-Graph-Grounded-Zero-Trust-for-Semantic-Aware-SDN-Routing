"""Fairer InSDN tests than the plain past -> future split.

    ~/kgzt-venv/bin/python fair_tests.py ../insdn_data          (run inside WSL)

The plain split (earliest 70% of all flows / latest 30%) turned out to be narrow: its test period
holds only Normal and DDoS, and its training period only about 56 normal flows. So:

  A. every class in the test: for EACH label, earliest 70% trains, latest 30% tests. All attack
     types and plenty of normal traffic appear on both sides, and each is still tested on later traffic.
  B. attack type never seen in training: remove one type (DDoS, DoS or Probe) from training entirely,
     then score that type plus the latest 30% of normal traffic. Can the model catch something new?

Models: the rules as written, a depth-3 decision tree, MLP (flow features), MLP + hand-made graph
features, GNN (mean of 5 seeds). Same sample and model recipes as the other InSDN results.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "live_demo"))
from gnn import GNNTrust, build_graph  # noqa: E402
from identity import assign_device_ids  # noqa: E402
from trust_model import (NUMERIC, SEED, build_features, flow_features, is_attack, load_insdn,  # noqa: E402
                         make_model, metrics, rule_trust_score)

warnings.filterwarnings("ignore")
internal = lambda name: str(name).startswith("192.168.")


def graph(df, X, y=None):
    return build_graph(df["Src Device"].tolist(), df["Dst Device"].tolist(), X, internal, y=y)


def models(df, y, Xf, Xg, raw, rule_pred, tr, te):
    """P(attack) on te from each model trained on tr."""
    out = {"Rules as written": rule_pred[te]}
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, class_weight="balanced", random_state=SEED)
    out["Decision tree (depth 3)"] = tree.fit(raw.iloc[tr], y[tr]).predict_proba(raw.iloc[te])[:, 1]
    out["MLP, flow features"] = make_model().fit(Xf.iloc[tr], y[tr]).predict_proba(Xf.iloc[te])[:, 1]
    out["MLP + graph features"] = make_model().fit(Xg.iloc[tr], y[tr]).predict_proba(Xg.iloc[te])[:, 1]
    Xn = Xf.to_numpy(np.float32)
    full = graph(df, Xn)
    out["GNN"] = [GNNTrust(seed=s).fit([graph(df.iloc[tr], Xn[tr], y=y[tr])]).predict(full)[te] for s in range(5)]
    return out


def row(y, p):
    if isinstance(p, list):      # several seeds: average the metrics
        return pd.DataFrame([row(y, q) for q in p]).mean().to_dict()
    pred = p >= 0.5
    return {**metrics(y, p), "false_alarm_rate": float(pred[y == 0].mean())}


def main(data_dir):
    df = assign_device_ids(load_insdn(data_dir)).sample(n=5000, random_state=SEED)
    df = df.sort_values("Timestamp", kind="stable").reset_index(drop=True)
    y = is_attack(df["Label"])
    Xf = flow_features(df)
    Xg = build_features(df, use_graph=True)
    raw = df[NUMERIC].astype(float)
    rule_pred = (np.round(df.apply(rule_trust_score, axis=1).to_numpy(), 3) < 0.7).astype(float)

    # position of each flow within its own label, in time order
    rank = df.groupby("Label").cumcount() / df.groupby("Label")["Label"].transform("size")

    # A) every class on both sides
    late = (rank >= 0.7).to_numpy()
    tr, te = np.flatnonzero(~late), np.flatnonzero(late)
    print(f"A. train {len(tr)} ({y[tr].mean():.1%} attack), test {len(te)} ({y[te].mean():.1%} attack)")
    print(f"   test labels: {df['Label'].iloc[te].value_counts().to_dict()}")
    print(f"   call-everything-attack would score accuracy {y[te].mean():.3f}")
    a = pd.DataFrame({k: row(y[te], p) for k, p in models(df, y, Xf, Xg, raw, rule_pred, tr, te).items()}).T.round(3)
    print(a.to_string())
    a.to_csv("results_insdn_5k/fair_test_every_class.csv")

    # B) one attack type never seen in training
    results = []
    for held in ["DDoS", "DoS", "Probe"]:
        is_held = (df["Label"] == held).to_numpy()
        normal = (df["Label"] == "Normal").to_numpy()
        tr = np.flatnonzero(~is_held & ~(normal & late))
        te = np.flatnonzero(is_held | (normal & late))
        scores = models(df, y, Xf, Xg, raw, rule_pred, tr, te)
        for name, p in scores.items():
            m = row(y[te], p)
            results.append({"held-out attack": held, "model": name, "attack_recall": m["recall"],
                            "false_alarm_rate": m["false_alarm_rate"], "f1": m["f1"]})
        print(f"\nB. {held} never seen: train {len(tr)}, test {len(te)} ({is_held.sum()} {held}, "
              f"{(normal & late).sum()} normal)", flush=True)
    b = pd.DataFrame(results).round(3)
    print("\n" + b.pivot(index="model", columns="held-out attack",
                         values=["attack_recall", "false_alarm_rate"]).to_string())
    b.to_csv("results_insdn_5k/fair_test_new_attack.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../insdn_data")
