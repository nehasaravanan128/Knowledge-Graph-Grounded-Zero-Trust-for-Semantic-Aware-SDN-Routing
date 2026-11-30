"""Can accuracy on never-seen source hosts be raised honestly?

    ~/kgzt-venv/bin/python new_hosts_improve.py ../insdn_data          (run inside WSL)

Test: the same 5,000 flows and the same 5 GroupKFold folds as new_hosts_compare.py.
Training: instead of the other ~4,000 sample flows, up to 30,000 normal and 30,000 attack flows from
the FULL dataset, always excluding every source IP held out in that fold.

Variants, all chosen only from training hosts, never from the test hosts:
  - models: gradient boosting, random forest, GNN (flow features)
  - features: all 33, or without host fingerprints (TCP window sizes, internal/external flags)
  - threshold: 0.5, or the best balanced accuracy over training hosts (inner leave-hosts-out)
"strict" also removes flows sent TO a held-out host, so nothing about it remains in training.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "live_demo"))
from gnn import GNNTrust, build_graph  # noqa: E402
from identity import assign_device_ids  # noqa: E402
from trust_model import SEED, flow_features, is_attack, load_insdn  # noqa: E402

warnings.filterwarnings("ignore")
PER_CLASS = 30000
FINGERPRINTS = ["Init Fwd Win Byts", "Init Bwd Win Byts", "src_internal", "dst_internal"]
internal = lambda name: str(name).startswith("192.168.")
MODELS = {
    "Gradient boosting": lambda: HistGradientBoostingClassifier(max_iter=200, class_weight="balanced",
                                                                random_state=SEED),
    "Random forest": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                                                    class_weight="balanced_subsample", random_state=SEED),
}


def balanced_pool(y, candidates, seed):
    rng = np.random.default_rng(seed)
    keep = []
    for cls in (0, 1):
        idx = candidates[y[candidates] == cls]
        keep.append(rng.choice(idx, size=min(PER_CLASS, len(idx)), replace=False))
    return np.concatenate(keep)


def inner_threshold(make, X, y, groups):
    """Best balanced accuracy on training hosts held out from an inner model."""
    p = np.zeros(len(y))
    for a, b in GroupKFold(3).split(X, y, groups):
        p[b] = make().fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
    grid = np.linspace(0.05, 0.95, 19)
    return float(grid[np.argmax([balanced_accuracy_score(y, p >= t) for t in grid])])


def summarise(name, y, preds, folds):
    fold_acc = [round(float((preds[te] == y[te]).mean()), 3) for _, te in folds]
    row = {"variant": name, "accuracy": round(float((preds == y).mean()), 3),
           "balanced_acc": round(balanced_accuracy_score(y, preds), 3), "f1": round(f1_score(y, preds), 3),
           "attacks_caught": round(float(preds[y == 1].mean()), 3),
           "false_alarms": round(float(preds[y == 0].mean()), 3), "per_fold": str(fold_acc)}
    print(row, flush=True)
    return row


def main(data_dir):
    full = assign_device_ids(load_insdn(data_dir)).reset_index(drop=True)
    sample_idx = full.sample(n=5000, random_state=SEED).sort_values("Timestamp", kind="stable").index.to_numpy()
    y_all = is_attack(full["Label"])
    F = flow_features(full).astype(np.float32)
    src, dst = full["Src IP"].to_numpy(), full["Dst IP"].to_numpy()
    y = y_all[sample_idx]
    folds = list(GroupKFold(5).split(sample_idx, y, src[sample_idx]))
    print(f"{len(full):,} flows; test sample {len(y)}; all-attack answer: accuracy {y.mean():.3f}, "
          f"balanced 0.500, F1 {f1_score(y, np.ones(len(y))):.3f}", flush=True)
    print("largest held-out hosts:", [pd.Series(src[sample_idx[te]]).value_counts().index[0] for _, te in folds])

    no_fp = [c for c in F.columns if c not in FINGERPRINTS]
    rows = []
    for model_name, make in MODELS.items():
        for feats, label in ((list(F.columns), "all features"), (no_fp, "no fingerprints")):
            plain, tuned = np.zeros(len(y), bool), np.zeros(len(y), bool)
            for f, (_, te) in enumerate(folds):
                pool = balanced_pool(y_all, np.flatnonzero(~np.isin(src, src[sample_idx[te]])), f)
                X, yp = F[feats].iloc[pool], y_all[pool]
                t = inner_threshold(make, X, yp, src[pool])
                p = make().fit(X, yp).predict_proba(F[feats].iloc[sample_idx[te]])[:, 1]
                plain[te], tuned[te] = p >= 0.5, p >= t
            rows.append(summarise(f"{model_name}, {label}, threshold 0.5", y, plain, folds))
            rows.append(summarise(f"{model_name}, {label}, tuned threshold", y, tuned, folds))

    # GNN on the larger pool: test flows join the training-pool graph, with no labels used
    Xn = F.to_numpy(np.float32)
    preds = np.zeros(len(y), bool)
    for f, (_, te) in enumerate(folds):
        pool = balanced_pool(y_all, np.flatnonzero(~np.isin(src, src[sample_idx[te]])), f)
        test = sample_idx[te]
        g_tr = build_graph(full["Src Device"].iloc[pool].tolist(), full["Dst Device"].iloc[pool].tolist(),
                           Xn[pool], internal, y=y_all[pool])
        both = np.r_[pool, test]
        g_all = build_graph(full["Src Device"].iloc[both].tolist(), full["Dst Device"].iloc[both].tolist(),
                            Xn[both], internal)
        preds[te] = GNNTrust(seed=0).fit([g_tr]).predict(g_all)[len(pool):] >= 0.5
        print(f"  GNN fold {f + 1}/5 done", flush=True)
    rows.append(summarise("GNN, all features, threshold 0.5", y, preds, folds))

    # strict: nothing about a held-out host remains, even as a destination
    make = MODELS["Gradient boosting"]
    for feats, label in ((list(F.columns), "all features"), (no_fp, "no fingerprints")):
        strict = np.zeros(len(y), bool)
        for f, (_, te) in enumerate(folds):
            held = src[sample_idx[te]]
            pool = balanced_pool(y_all, np.flatnonzero(~np.isin(src, held) & ~np.isin(dst, held)), f)
            X, yp = F[feats].iloc[pool], y_all[pool]
            t = inner_threshold(make, X, yp, src[pool])
            strict[te] = make().fit(X, yp).predict_proba(F[feats].iloc[sample_idx[te]])[:, 1] >= t
        rows.append(summarise(f"STRICT gradient boosting, {label}, tuned threshold", y, strict, folds))

    pd.DataFrame(rows).to_csv("results_insdn_5k/new_hosts_improve.csv", index=False)
    print("saved results_insdn_5k/new_hosts_improve.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../insdn_data")
