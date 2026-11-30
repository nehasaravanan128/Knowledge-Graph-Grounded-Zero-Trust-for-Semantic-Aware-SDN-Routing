"""Does a second network help? InSDN + CIC-IDS2017, flow-level models only.

    ~/kgzt-venv/bin/python cross_network.py ../insdn_data ../cicids2017_data     (run inside WSL)

This CIC-IDS2017 copy (MachineLearningCSV) has no IPs, timestamps or protocol, so no graph or GNN can use
it and its own hosts cannot be held out. Only features both datasets share are used: the 18 CICFlowMeter
measurements, 3 ratios and the service from the destination port.

  1. within each network  random 70/30, for reference
  2. across networks      train on one, test on the other
  3. the InSDN new-host test: the same 5,000 flows and 5 folds as new_hosts_improve.py, trained with and
     without CIC-IDS2017 flows added. Held-out source IPs are always excluded from the InSDN part.
All at threshold 0.5. Results are reported for every variant.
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
from trust_model import NUMERIC, SEED, SERVICE_PORTS, is_attack, load_insdn, make_model

warnings.filterwarnings("ignore")
PER_CLASS = 30000
CIC_NAMES = {"Destination Port": "Dst Port", "Flow Bytes/s": "Flow Byts/s", "Flow Packets/s": "Flow Pkts/s",
             "Total Fwd Packets": "Tot Fwd Pkts", "Total Backward Packets": "Tot Bwd Pkts",
             "Total Length of Fwd Packets": "TotLen Fwd Pkts", "Fwd Packet Length Std": "Fwd Pkt Len Std",
             "Packet Length Std": "Pkt Len Std", "SYN Flag Count": "SYN Flag Cnt", "RST Flag Count": "RST Flag Cnt",
             "URG Flag Count": "URG Flag Cnt", "PSH Flag Count": "PSH Flag Cnt", "FIN Flag Count": "FIN Flag Cnt",
             "Init_Win_bytes_forward": "Init Fwd Win Byts", "Init_Win_bytes_backward": "Init Bwd Win Byts",
             "act_data_pkt_fwd": "Fwd Act Data Pkts"}
MODELS = {"Random forest": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                                                          class_weight="balanced_subsample", random_state=SEED),
          "Gradient boosting": lambda: HistGradientBoostingClassifier(max_iter=200, class_weight="balanced",
                                                                      random_state=SEED),
          "MLP": make_model}


def shared_features(df):
    X = pd.DataFrame(index=df.index)
    for c in NUMERIC:
        v = pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy(float)
        X[c] = np.sign(v) * np.log1p(np.abs(v))
    fwd = df["Tot Fwd Pkts"].clip(lower=1)
    X["bwd_fwd_ratio"] = df["Tot Bwd Pkts"] / fwd
    X["act_data_ratio"] = df["Fwd Act Data Pkts"] / fwd
    X["zero_bwd"] = (df["Tot Bwd Pkts"] == 0).astype(float)
    port = df["Dst Port"].astype(int)
    for name, ports in SERVICE_PORTS.items():
        X[f"svc_{name}"] = port.isin(ports).astype(float)
    return X.astype(np.float32)


def load_cic(path):
    frames = []
    for f in sorted(glob.glob(f"{path}/*.csv")):
        d = pd.read_csv(f, encoding="latin-1", low_memory=False, skipinitialspace=True)
        d.columns = d.columns.str.strip()
        frames.append(d.rename(columns=CIC_NAMES)[["Dst Port", "Label"] + NUMERIC])
    d = pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna()
    d["Label"] = d["Label"].astype(str).str.strip()
    d["attack"] = (d["Label"] != "BENIGN").astype(int)
    return d.reset_index(drop=True)


def pool(y, candidates, seed):
    rng = np.random.default_rng(seed)
    out = []
    for cls in (0, 1):
        idx = candidates[y[candidates] == cls]
        out.append(rng.choice(idx, size=min(PER_CLASS, len(idx)), replace=False))
    return np.concatenate(out)


def report(name, y, pred, folds=None):
    row = {"test": name, "accuracy": round(float((pred == y).mean()), 3),
           "balanced_acc": round(balanced_accuracy_score(y, pred), 3), "f1": round(f1_score(y, pred), 3),
           "attacks_caught": round(float(pred[y == 1].mean()), 3), "false_alarms": round(float(pred[y == 0].mean()), 3)}
    if folds:
        row["per_fold"] = str([round(float((pred[te] == y[te]).mean()), 3) for _, te in folds])
    print(row, flush=True)
    return row


def main(insdn_dir, cic_dir):
    full = assign_device_ids(load_insdn(insdn_dir)).reset_index(drop=True)
    cic = load_cic(cic_dir)
    yI, yC = is_attack(full["Label"]), cic["attack"].to_numpy()
    FI, FC = shared_features(full), shared_features(cic)
    print(f"InSDN {len(full):,} flows ({yI.mean():.1%} attack); CIC-IDS2017 {len(cic):,} flows ({yC.mean():.1%} attack); "
          f"{FI.shape[1]} shared features", flush=True)
    print("CIC labels:", cic["Label"].value_counts().to_dict(), flush=True)
    print("median, InSDN vs CIC:\n" + pd.DataFrame({"InSDN": FI.median(), "CIC": FC.median()}).round(2).T.to_string(), flush=True)

    rows = []
    rng = np.random.default_rng(SEED)
    testI = full.sample(n=5000, random_state=SEED).sort_values("Timestamp", kind="stable").index.to_numpy()
    y = yI[testI]
    testC = rng.choice(len(cic), size=100000, replace=False)
    restC = np.setdiff1d(np.arange(len(cic)), testC)
    restI = np.setdiff1d(np.arange(len(full)), testI)
    print(f"\nall-attack answer: InSDN test accuracy {y.mean():.3f}; all-normal answer: CIC test accuracy {1 - yC[testC].mean():.3f}")

    # 1 and 2
    for name, make in MODELS.items():
        a = pool(yI, restI, 0)
        b = pool(yC, restC, 0)
        mI = make().fit(FI.iloc[a], yI[a])
        mC = make().fit(FC.iloc[b], yC[b])
        rows.append(report(f"{name}: within InSDN (random)", y, mI.predict(FI.iloc[testI])))
        rows.append(report(f"{name}: within CIC (random)", yC[testC], mC.predict(FC.iloc[testC])))
        rows.append(report(f"{name}: train InSDN -> test CIC", yC[testC], mI.predict(FC.iloc[testC])))
        rows.append(report(f"{name}: train CIC -> test InSDN", y, mC.predict(FI.iloc[testI])))

    # 3 the InSDN new-host test
    src = full["Src IP"].to_numpy()
    folds = list(GroupKFold(5).split(testI, y, src[testI]))
    for name, make in MODELS.items():
        for with_cic in (False, True):
            pred = np.zeros(len(y), dtype=int)
            for f, (_, te) in enumerate(folds):
                a = pool(yI, np.flatnonzero(~np.isin(src, src[testI[te]])), f)
                Xtr, ytr = FI.iloc[a], yI[a]
                if with_cic:
                    b = pool(yC, np.arange(len(cic)), f)
                    Xtr, ytr = pd.concat([Xtr, FC.iloc[b]]), np.r_[ytr, yC[b]]
                pred[te] = make().fit(Xtr, ytr).predict(FI.iloc[testI[te]])
            rows.append(report(f"{name}: new hosts, {'InSDN + CIC' if with_cic else 'InSDN only'}", y, pred, folds))

    pd.DataFrame(rows).to_csv("results_insdn_5k/cross_network.csv", index=False)
    print("saved results_insdn_5k/cross_network.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../insdn_data", sys.argv[2] if len(sys.argv) > 2 else "../cicids2017_data")
