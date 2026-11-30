"""Catch more attacks on never-seen hosts, with false alarms kept at or below 10%.

    ~/kgzt-venv/bin/python recall_tuning.py ../insdn_data ../cicids2017_data     (run inside WSL)

Model: gradient boosting, 76 features, InSDN + 120k per class from CIC-IDS2017 (cross_network_rich.py).
Rule fixed before running: highest attacks caught with mean false alarms <= 10%.
  Development: 3 random samples (seeds 7, 123, 2026; drawn differently from cross_network_confirm.py). They
               choose the attack weight (1 or 5) and the threshold, and show which labels are missed.
  Confirmation: 3 new samples (11, 22, 33), scored once with that choice; nothing is tuned on them.
"""
import glob
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from cross_network_rich import features, pool, read_csvs
from identity import assign_device_ids
from trust_model import is_attack, load_insdn

warnings.filterwarnings("ignore")
MAX_FALSE_ALARMS = 0.10
THRESHOLDS = np.round(np.r_[0.01, 0.02, 0.03, 0.05, np.arange(0.1, 0.95, 0.05)], 2)


def score_sample(seed, weight, FI, FC, yI, yC, src):
    """Out-of-fold P(attack) for one sample, with its source hosts held out of training."""
    n = len(yI)
    test = np.random.default_rng(seed).choice(n, size=5000, replace=False)
    y, p = yI[test], np.zeros(5000)
    folds = list(GroupKFold(5).split(test, y, src[test]))
    for f, (_, te) in enumerate(folds):
        a = pool(yI, np.flatnonzero(~np.isin(src, src[test[te]])), f, 30000)
        b = pool(yC, np.arange(len(yC)), f, 120000)
        model = HistGradientBoostingClassifier(max_iter=200, class_weight={0: 1, 1: weight}, random_state=42)
        model.fit(pd.concat([FI.iloc[a], FC.iloc[b]]), np.r_[yI[a], yC[b]])
        p[te] = model.predict_proba(FI.iloc[test[te]])[:, 1]
    return test, y, p, folds


def rates(y, p, t):
    pred = p >= t
    return {"accuracy": (pred == y).mean(), "attacks_caught": pred[y == 1].mean(), "false_alarms": pred[y == 0].mean()}


def main(insdn_dir, cic_dir):
    base = assign_device_ids(load_insdn(insdn_dir))
    raw = pd.concat(read_csvs([f"{insdn_dir}/{n}" for n in ("Normal_data.csv", "OVS.csv", "metasploitable-2.csv")]),
                    ignore_index=True).loc[base.index].reset_index(drop=True)
    base = base.reset_index(drop=True)
    cic = pd.concat(read_csvs(sorted(glob.glob(f"{cic_dir}/*.csv")), encoding="latin-1"), ignore_index=True)
    cic = cic.drop(columns=["Fwd Header Length.1"])
    i_cols, c_cols = list(raw.columns[7:-1]), list(cic.columns[1:-1])
    cic = cic.rename(columns=dict(zip(c_cols, i_cols)))
    FI = features(raw, i_cols, "Dst Port", "Tot Fwd Pkts", "Tot Bwd Pkts", "Fwd Act Data Pkts")
    FC = features(cic, i_cols, "Destination Port", "Tot Fwd Pkts", "Tot Bwd Pkts", "Fwd Act Data Pkts")
    yI = is_attack(base["Label"])
    yC = (cic["Label"].astype(str).str.strip() != "BENIGN").astype(int).to_numpy()
    src = base["Src IP"].to_numpy()

    curve, stash = [], {}
    for weight in (1, 5):
        for seed in (7, 123, 2026):
            test, y, p, folds = score_sample(seed, weight, FI, FC, yI, yC, src)
            stash[(weight, seed)] = (test, y, p)
            for t in THRESHOLDS:
                curve.append({"weight": weight, "seed": seed, "threshold": t, **rates(y, p, t)})
            print(f"dev weight {weight} sample {seed} done", flush=True)
    curve = pd.DataFrame(curve)
    mean = curve.groupby(["weight", "threshold"])[["accuracy", "attacks_caught", "false_alarms"]].mean().round(3)
    print("\ndevelopment curve:\n" + mean.to_string(), flush=True)
    ok = mean[mean["false_alarms"] <= MAX_FALSE_ALARMS]
    weight, threshold = ok["attacks_caught"].idxmax()
    print(f"\nchosen by the rule: weight {weight}, threshold {threshold}: {ok.loc[(weight, threshold)].to_dict()}", flush=True)

    # which attacks are missed at the chosen setting, development samples
    test, y, p = zip(*[stash[(weight, s)] for s in (7, 123, 2026)])
    test, y, p = np.concatenate(test), np.concatenate(y), np.concatenate(p)
    d = pd.DataFrame({"label": base["Label"].iloc[test].to_numpy(), "host": src[test], "caught": p >= threshold, "attack": y})
    a = d[d["attack"] == 1]
    print("\ncaught by label:\n" + a.groupby("label")["caught"].agg(["size", "mean"]).round(3).to_string())
    top = a["host"].value_counts().head(5).index
    print("\ncaught by source host (largest):\n" + a[a["host"].isin(top)].groupby("host")["caught"].agg(["size", "mean"]).round(3).to_string())
    big = a[a["host"] == top[0]]
    print(f"\ncaught for {top[0]} by label:\n" + big.groupby("label")["caught"].agg(["size", "mean"]).round(3).to_string(), flush=True)

    # confirmation on new samples, chosen setting and the earlier default
    rows = []
    for seed in (11, 22, 33):
        _, y, p, folds = score_sample(seed, weight, FI, FC, yI, yC, src)
        r = {"seed": seed, "setting": f"weight {weight}, threshold {threshold}", **rates(y, p, threshold)}
        rows.append(r)
        print(r, flush=True)
        if not (weight == 1 and threshold == 0.5):
            _, y0, p0, _ = score_sample(seed, 1, FI, FC, yI, yC, src)
            r0 = {"seed": seed, "setting": "weight 1, threshold 0.5 (before)", **rates(y0, p0, 0.5)}
            rows.append(r0)
            print(r0, flush=True)
    r = pd.DataFrame(rows)
    print("\nnew samples, mean:\n" + r.groupby("setting")[["accuracy", "attacks_caught", "false_alarms"]].mean().round(3).to_string())
    r.to_csv("results_insdn_5k/recall_tuning_confirm.csv", index=False)
    mean.to_csv("results_insdn_5k/recall_tuning_curve.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../insdn_data", sys.argv[2] if len(sys.argv) > 2 else "../cicids2017_data")
