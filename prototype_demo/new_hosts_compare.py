"""All models on source hosts never seen in training: same 5 folds as overfit_check.py.

    python new_hosts_compare.py ../insdn_data
"""
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier

from identity import assign_device_ids
from trust_model import (NUMERIC, SEED, build_features, is_attack, load_insdn, make_model, metrics,
                         rule_trust_score)


def main(data_dir):
    df = assign_device_ids(load_insdn(data_dir)).sample(n=5000, random_state=SEED)
    df = df.sort_values("Timestamp", kind="stable").reset_index(drop=True)
    y = is_attack(df["Label"])
    raw = df[NUMERIC].astype(float)
    Xf, Xg = build_features(df, use_graph=False), build_features(df, use_graph=True)
    trust = np.round(df.apply(rule_trust_score, axis=1).to_numpy(), 3)
    models = {"Decision tree, depth 3": (raw, lambda: DecisionTreeClassifier(
                  max_depth=3, min_samples_leaf=20, class_weight="balanced", random_state=SEED)),
              "MLP, flow features": (Xf, make_model), "MLP + graph features": (Xg, make_model)}
    folds = list(GroupKFold(5).split(raw, y, df["Src IP"]))
    rows = {"Rules as written": metrics(y, (trust < 0.7).astype(float))}
    per_fold = {"Rules as written": [((trust[te] < 0.7) == y[te]).mean() for _, te in folds]}
    for name, (X, make) in models.items():
        p = np.zeros(len(y))
        for tr, te in folds:
            p[te] = make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        rows[name] = metrics(y, p)
        per_fold[name] = [((p[te] >= 0.5) == y[te]).mean() for _, te in folds]
    hosts = [df["Src IP"].iloc[te].value_counts().index[0] for _, te in folds]
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("\naccuracy per fold (largest held-out host):")
    print(pd.DataFrame(per_fold, index=hosts).round(3).T.to_string())
    pd.DataFrame(rows).T.round(3).to_csv("results_insdn_5k/new_hosts_compare.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../insdn_data")
