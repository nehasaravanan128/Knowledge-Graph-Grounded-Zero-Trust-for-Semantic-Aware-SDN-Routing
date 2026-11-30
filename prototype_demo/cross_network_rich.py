"""Second round on the InSDN new-host test: all 76 shared CICFlowMeter measurements.

    ~/kgzt-venv/bin/python cross_network_rich.py ../insdn_data ../cicids2017_data     (run inside WSL)

Same 5,000 test flows and 5 folds as new_hosts_improve.py and cross_network.py. Held-out source IPs are
excluded from the InSDN training part. Every variant is reported, all at threshold 0.5.
  - InSDN + CIC with 30,000 per class from each network: RF, GB, MLP, and their averaged scores
  - InSDN + CIC with 120,000 per class from CIC: averaged scores
"""
import glob
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

from identity import assign_device_ids
from trust_model import SEED, SERVICE_PORTS, is_attack, load_insdn, make_model

warnings.filterwarnings("ignore")
MODELS = {"Random forest": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                                                          class_weight="balanced_subsample", random_state=SEED),
          "Gradient boosting": lambda: HistGradientBoostingClassifier(max_iter=200, class_weight="balanced",
                                                                      random_state=SEED),
          "MLP": make_model}


def read_csvs(files, **kw):
    frames = []
    for f in files:
        d = pd.read_csv(f, low_memory=False, skipinitialspace=True, **kw)
        d.columns = d.columns.str.strip()
        frames.append(d)
    return frames


def features(df, cols, port, fwd, bwd, act):
    v = df[cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(float)
    X = pd.DataFrame(np.sign(v) * np.log1p(np.abs(v)), columns=cols, index=df.index)
    f = pd.to_numeric(df[fwd], errors="coerce").fillna(0).clip(lower=1)
    X["bwd_fwd_ratio"] = pd.to_numeric(df[bwd], errors="coerce").fillna(0) / f
    X["act_data_ratio"] = pd.to_numeric(df[act], errors="coerce").fillna(0) / f
    p = pd.to_numeric(df[port], errors="coerce").fillna(-1).astype(int)
    for name, ports in SERVICE_PORTS.items():
        X[f"svc_{name}"] = p.isin(ports).astype(float)
    return X.astype(np.float32)


def pool(y, candidates, seed, n):
    rng = np.random.default_rng(seed)
    out = []
    for cls in (0, 1):
        idx = candidates[y[candidates] == cls]
        out.append(rng.choice(idx, size=min(n, len(idx)), replace=False))
    return np.concatenate(out)


def report(name, y, pred, folds):
    row = {"variant": name, "accuracy": round(float((pred == y).mean()), 3),
           "balanced_acc": round(balanced_accuracy_score(y, pred), 3), "f1": round(f1_score(y, pred), 3),
           "attacks_caught": round(float(pred[y == 1].mean()), 3), "false_alarms": round(float(pred[y == 0].mean()), 3),
           "per_fold": str([round(float((pred[te] == y[te]).mean()), 3) for _, te in folds])}
    print(row, flush=True)
    return row


def main(insdn_dir, cic_dir):
    base = assign_device_ids(load_insdn(insdn_dir))      # same rows and order as the other scripts
    raw = pd.concat(read_csvs([f"{insdn_dir}/{n}" for n in ("Normal_data.csv", "OVS.csv", "metasploitable-2.csv")]),
                    ignore_index=True).loc[base.index].reset_index(drop=True)
    base = base.reset_index(drop=True)
    cic = pd.concat(read_csvs(sorted(glob.glob(f"{cic_dir}/*.csv")), encoding="latin-1"), ignore_index=True)
    cic = cic.drop(columns=["Fwd Header Length.1"])
    # the 76 measurements appear in the same order in both datasets
    i_cols = list(raw.columns[7:-1])
    c_cols = list(cic.columns[1:-1])
    assert len(i_cols) == len(c_cols) == 76, (len(i_cols), len(c_cols))
    print("first and last pairs:", list(zip(i_cols, c_cols))[:3], list(zip(i_cols, c_cols))[-3:], flush=True)
    cic = cic.rename(columns=dict(zip(c_cols, i_cols)))
    FI = features(raw, i_cols, "Dst Port", "Tot Fwd Pkts", "Tot Bwd Pkts", "Fwd Act Data Pkts")
    FC = features(cic, i_cols, "Destination Port", "Tot Fwd Pkts", "Tot Bwd Pkts", "Fwd Act Data Pkts")
    yI = is_attack(base["Label"])
    yC = (cic["Label"].astype(str).str.strip() != "BENIGN").astype(int).to_numpy()
    src = base["Src IP"].to_numpy()
    testI = base.sample(n=5000, random_state=SEED).sort_values("Timestamp", kind="stable").index.to_numpy()
    y = yI[testI]
    folds = list(GroupKFold(5).split(testI, y, src[testI]))
    print(f"{FI.shape[1]} features; test {len(y)} ({y.mean():.3f} attack, the all-attack accuracy)", flush=True)

    rows = []
    for n_cic, label in ((30000, "30k"), (120000, "120k")):
        scores = {name: np.zeros(len(y)) for name in MODELS}
        for f, (_, te) in enumerate(folds):
            a = pool(yI, np.flatnonzero(~np.isin(src, src[testI[te]])), f, 30000)
            b = pool(yC, np.arange(len(cic)), f, n_cic)
            Xtr, ytr = pd.concat([FI.iloc[a], FC.iloc[b]]), np.r_[yI[a], yC[b]]
            for name, make in MODELS.items():
                scores[name][te] = make().fit(Xtr, ytr).predict_proba(FI.iloc[testI[te]])[:, 1]
            print(f"  CIC {label}: fold {f + 1}/5 done", flush=True)
        for name, p in scores.items():
            rows.append(report(f"{name}, 76 features, CIC {label}", y, (p >= 0.5).astype(int), folds))
        ens = np.mean(list(scores.values()), axis=0)
        rows.append(report(f"Averaged scores, 76 features, CIC {label}", y, (ens >= 0.5).astype(int), folds))
    pd.DataFrame(rows).to_csv("results_insdn_5k/cross_network_rich.csv", index=False)
    print("saved results_insdn_5k/cross_network_rich.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../insdn_data", sys.argv[2] if len(sys.argv) > 2 else "../cicids2017_data")
