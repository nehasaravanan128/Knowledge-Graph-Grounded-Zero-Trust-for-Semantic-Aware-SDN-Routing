"""How far can the hand-written Layer 3 rules go once they are tuned from data?

    python rules_tuning.py ../insdn_data

Same 5,000-flow InSDN sample, 5-fold cross-validation: anything tuned is tuned on 4 folds and scored
on the 5th, so no result is fitted to the flows it is measured on.

  1. rules as written      the 17 penalties, start at 0.9, attack if trust < 0.7 (no tuning)
  2. tuned threshold       same score, the cut-off chosen on the training folds
  3. learned weights       same 17 yes/no rule signals, weights learned by logistic regression
                           (still a readable rule list: one weight per rule)
  4. learned MLP           the 33 flow features (for comparison)
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text

from trust_model import NUMERIC, SEED, build_features, is_attack, load_insdn, make_model, metrics


def rule_signals(df):
    """Each hand-written penalty as a yes/no signal (the exact conditions of rule_trust_score)."""
    s = pd.DataFrame(index=df.index)
    s["SYN > 5"] = df["SYN Flag Cnt"] > 5
    s["pkts/s > 10,000"] = df["Flow Pkts/s"] > 10000
    s["RST > 5"] = df["RST Flag Cnt"] > 5
    s["URG > 0"] = df["URG Flag Cnt"] > 0
    s["no reply packets"] = df["Tot Bwd Pkts"] == 0
    s["bytes/s > 1e6"] = df["Flow Byts/s"] > 1e6
    s["short + big burst"] = (df["Flow Duration"] < 1000) & (df["TotLen Fwd Pkts"] > 10000)
    s["IAT std < 10"] = df["Flow IAT Std"] < 10
    s["idle mean < 100"] = df["Idle Mean"] < 100
    s["uniform fwd sizes"] = (df["Fwd Pkt Len Std"] == 0) & (df["Tot Fwd Pkts"] > 10)
    s["uniform sizes"] = (df["Pkt Len Std"] == 0) & (df["Tot Fwd Pkts"] > 10)
    s["fwd window <= 0"] = df["Init Fwd Win Byts"] <= 0
    s["bwd window <= 0"] = df["Init Bwd Win Byts"] <= 0
    fwd = df["Tot Fwd Pkts"].clip(lower=1)
    s["low data ratio"] = (df["Tot Fwd Pkts"] > 10) & (df["Fwd Act Data Pkts"] / fwd < 0.1)
    s["PSH > 100"] = df["PSH Flag Cnt"] > 100
    s["FIN > 10"] = df["FIN Flag Cnt"] > 10
    return s.astype(float)


WEIGHTS = np.array([0.15, 0.15, 0.10, 0.10, 0.10, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05,
                    0.05, 0.05, 0.05])     # the penalties as written in the mid-review code


def main(data_dir):
    df = load_insdn(data_dir).sample(n=5000, random_state=SEED).reset_index(drop=True)
    y = is_attack(df["Label"])
    S = rule_signals(df)
    # rounded as the original code did: 535 flows score exactly 0.700, which the rules ALLOW (trust
    # >= 0.7); without rounding, float error tips some just below 0.7 and counts them as attacks
    trust = np.round(np.clip(0.9 - S.to_numpy() @ WEIGHTS, 0, 1), 3)
    rule_attack = 1 - trust                                            # P(attack) = 1 - trust
    X = build_features(df, use_graph=False)

    # 3b) rules whose conditions AND thresholds are learned: shallow decision trees on the same
    #     18 raw measurements the hand-written rules use (no ports, IPs or labels)
    raw = df[NUMERIC].astype(float)
    p = {k: np.zeros(len(y)) for k in ["tuned", "logistic", "mlp", "tree2", "tree3", "tree4"]}
    cuts, coefs = [], []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(S, y):
        # 2) best cut-off on the training folds (by accuracy)
        grid = np.unique(rule_attack[tr])
        acc = [((rule_attack[tr] >= c) == y[tr]).mean() for c in grid]
        cut = grid[int(np.argmax(acc))]
        cuts.append(cut)
        p["tuned"][te] = (rule_attack[te] >= cut).astype(float)
        # 3) learned weights for the same rule signals
        lr = LogisticRegression(max_iter=1000).fit(S.iloc[tr], y[tr])
        coefs.append(lr.coef_[0])
        p["logistic"][te] = lr.predict_proba(S.iloc[te])[:, 1]
        for depth in (2, 3, 4):
            tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20, class_weight="balanced",
                                          random_state=SEED).fit(raw.iloc[tr], y[tr])
            p[f"tree{depth}"][te] = tree.predict_proba(raw.iloc[te])[:, 1]
        # 4) learned MLP on the flow features
        p["mlp"][te] = make_model().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]

    rows = {"1. Rules as written (cut 0.7 trust)": metrics(y, (trust < 0.7).astype(float)),
            "2. Same rules, threshold tuned": metrics(y, p["tuned"]),
            "3. Same rule signals, weights learned": metrics(y, p["logistic"]),
            "3b. Learned rules, decision tree depth 2": metrics(y, p["tree2"]),
            "3b. Learned rules, decision tree depth 3": metrics(y, p["tree3"]),
            "3b. Learned rules, decision tree depth 4": metrics(y, p["tree4"]),
            "4. Learned MLP (flow features)": metrics(y, p["mlp"])}
    table = pd.DataFrame(rows).T.round(3)
    print(table.to_string())
    print(f"\ntuned cut-offs per fold (P(attack)): {np.round(cuts, 3)}  "
          f"= trust below {np.round(1 - np.mean(cuts), 3)}")
    w = pd.Series(np.mean(coefs, 0), index=S.columns).sort_values()
    print("\nlearned weight per rule (positive = more likely attack):\n" + w.round(2).to_string())
    fire = S.groupby(y).mean().T.round(3)
    fire.columns = ["fires on normal", "fires on attack"]
    print("\nhow often each rule fires:\n" + fire.to_string())
    table.to_csv("results_insdn_5k/rules_tuning.csv")
    # the learned rule set itself (depth 3, fitted on all 5,000 flows), readable as if-then rules
    final = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, class_weight="balanced",
                                   random_state=SEED).fit(raw, y)
    text = export_text(final, feature_names=list(raw.columns), decimals=1, class_names=["normal", "attack"])
    print("\nlearned rules (depth 3):\n" + text)
    open("results_insdn_5k/learned_rules_depth3.txt", "w").write(text)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../insdn_data")
