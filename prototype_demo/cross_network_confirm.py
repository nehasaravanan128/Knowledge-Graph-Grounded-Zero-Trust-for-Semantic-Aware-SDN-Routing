"""Clean confirmation of the variant chosen on the earlier folds: gradient boosting, 76 features,
InSDN + 120k per class from CIC-IDS2017. Nothing is tuned here.

    ~/kgzt-venv/bin/python cross_network_confirm.py ../insdn_data ../cicids2017_data     (run inside WSL)

Each of 3 fresh InSDN test samples (5,000 flows, new random seeds, new host groupings) is scored with held-out
source IPs excluded from training, with and without the CIC-IDS2017 flows. Host groupings still contain the
same few InSDN hosts, so this checks the selection effect, not new-network performance.
"""
import glob
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from cross_network_rich import features, pool, read_csvs, report
from identity import assign_device_ids
from trust_model import is_attack, load_insdn

warnings.filterwarnings("ignore")


def model():
    return HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=42)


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

    rows = []
    for seed in (7, 123, 2026):
        test = base.sample(n=5000, random_state=seed).index.to_numpy()
        y = yI[test]
        order = np.random.default_rng(seed).permutation(len(test))      # new host groupings
        test, y = test[order], y[order]
        folds = list(GroupKFold(5).split(test, y, src[test]))
        print(f"sample seed {seed}: all-attack accuracy {y.mean():.3f}; largest held-out hosts "
              f"{[pd.Series(src[test[te]]).value_counts().index[0] for _, te in folds]}", flush=True)
        for with_cic in (False, True):
            pred = np.zeros(len(y), dtype=int)
            for f, (_, te) in enumerate(folds):
                a = pool(yI, np.flatnonzero(~np.isin(src, src[test[te]])), f, 30000)
                Xtr, ytr = FI.iloc[a], yI[a]
                if with_cic:
                    b = pool(yC, np.arange(len(cic)), f, 120000)
                    Xtr, ytr = pd.concat([Xtr, FC.iloc[b]]), np.r_[ytr, yC[b]]
                pred[te] = model().fit(Xtr, ytr).predict(FI.iloc[test[te]])
            rows.append({"seed": seed, **report("InSDN + CIC" if with_cic else "InSDN only", y, pred, folds)})
    r = pd.DataFrame(rows)
    r.to_csv("results_insdn_5k/cross_network_confirm.csv", index=False)
    print("\nmean of 3 fresh samples:\n" + r.groupby("variant")[["accuracy", "balanced_acc", "f1", "attacks_caught", "false_alarms"]].mean().round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../insdn_data", sys.argv[2] if len(sys.argv) > 2 else "../cicids2017_data")
