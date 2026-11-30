"""Is the GNN's 1.000 on fair test A overfitting, memorising hosts, or just an easy test?

    ~/kgzt-venv/bin/python overfit_check.py ../insdn_data          (run inside WSL)

Fair test A = earliest 70% of each label trains, latest 30% tests. Checks:

  1. train vs test curves   classic overfitting: training keeps improving while test gets worse
  2. seen vs new hosts      test A's flows split by whether their source device was in training
  3. new hosts only         whole source hosts held out of training, pooled over 5 folds
  4. what is it using?      flow features erased (structure only) / graph rewired at random
                            (flow features only) / degree features erased
  5. fewer labels           1%, 5%, 25% of the training labels: an easy test stays near 1.0
  6. time gap               train on the earliest 40% of each label, so a 30% gap precedes the test
  7. shuffled labels        must fall to the trivial answer on test A
  8. how easy is the test?  a single-feature rule (decision stump) and a depth-3 tree
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "live_demo"))
from gnn import EdgeGNN, GNNTrust, build_graph  # noqa: E402
from identity import assign_device_ids  # noqa: E402
from trust_model import NUMERIC, SEED, flow_features, is_attack, load_insdn, metrics  # noqa: E402

warnings.filterwarnings("ignore")
internal = lambda name: str(name).startswith("192.168.")
SEEDS = range(3)


def graph(df, X, y=None, mask=None):
    return build_graph(df["Src Device"].tolist(), df["Dst Device"].tolist(), X, internal, y=y, mask=mask)


def fit_predict(df, X, y, tr, te, seed, labelled=None, zero_x=False):
    """Same recipe as the published GNN. labelled: positions in tr that keep their label."""
    mask = None if labelled is None else np.isin(np.arange(len(tr)), labelled)
    g_train = graph(df.iloc[tr], X[tr], y=y[tr], mask=mask)
    g_full = graph(df, X)
    if zero_x:
        g_train.x = torch.zeros_like(g_train.x)
        g_full.x = torch.zeros_like(g_full.x)
    return GNNTrust(seed=seed).fit([g_train]).predict(g_full)[te]


def result(y, p):
    pred = p >= 0.5
    m = metrics(y, p)
    return {"accuracy": m["accuracy"], "f1": m["f1"], "recall": m["recall"],
            "false_alarms": float(pred[y == 0].mean()), "roc_auc": m["roc_auc"]}


def mean_result(y, ps):
    return pd.DataFrame([result(y, p) for p in ps]).mean().round(3).to_dict()


def learning_curves(df, X, y, tr, te, epochs=60):
    """Train and test log-loss and accuracy at each epoch of the published recipe."""
    gt = GNNTrust(seed=0)
    g_train = graph(df.iloc[tr], X[tr], y=y[tr])
    g_full = graph(df, X)
    flows = g_train.edge_attr[:, :-1]
    gt.mu, gt.sd = flows.mean(0), flows.std(0).clamp_min(1e-6)
    g_train, g_full = gt._norm(g_train), gt._norm(g_full)
    torch.manual_seed(0)
    model = EdgeGNN(g_train.x.shape[1], g_train.edge_attr.shape[1], 64)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    ytr = g_train.y
    pos = ytr.mean().clamp(0.01, 0.99)
    w = torch.where(ytr > 0.5, 0.5 / pos, 0.5 / (1 - pos))
    yte = torch.tensor(y[te], dtype=torch.float32)
    rows = []
    for ep in range(epochs):
        model.train()
        loss = nn.functional.binary_cross_entropy_with_logits(model(g_train), ytr, weight=w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % 10 == 9 or ep < 3:
            model.eval()
            with torch.no_grad():
                ltr, lte = model(g_train), model(g_full)[te]
            rows.append({"epoch": ep + 1,
                         "train_loss": nn.functional.binary_cross_entropy_with_logits(ltr, ytr).item(),
                         "test_loss": nn.functional.binary_cross_entropy_with_logits(lte, yte).item(),
                         "train_acc": ((ltr > 0).float() == ytr).float().mean().item(),
                         "test_acc": ((lte > 0).float() == yte).float().mean().item()})
    return pd.DataFrame(rows).round(4)


def main(data_dir):
    df = assign_device_ids(load_insdn(data_dir)).sample(n=5000, random_state=SEED)
    df = df.sort_values("Timestamp", kind="stable").reset_index(drop=True)
    y = is_attack(df["Label"])
    X = flow_features(df).to_numpy(np.float32)
    rank = (df.groupby("Label").cumcount() / df.groupby("Label")["Label"].transform("size")).to_numpy()
    tr, te = np.flatnonzero(rank < 0.7), np.flatnonzero(rank >= 0.7)
    yt = y[te]
    rows = {}
    print(f"test A: train {len(tr)}, test {len(te)} ({yt.mean():.1%} attack; all-attack answer scores {yt.mean():.3f})")

    print("\n1. train vs test curves (seed 0):")
    print(learning_curves(df, X, y, tr, te).to_string(index=False))

    base = [fit_predict(df, X, y, tr, te, s) for s in SEEDS]
    rows["GNN, as published"] = mean_result(yt, base)

    seen = df["Src Device"].iloc[te].isin(set(df["Src Device"].iloc[tr])).to_numpy()
    print(f"\n2. test flows whose source device was in training: {seen.mean():.1%}")
    for name, m in (("seen source", seen), ("new source", ~seen)):
        if m.sum():
            print(f"   {name}: {m.sum()} flows, {yt[m].mean():.1%} attack, "
                  f"accuracy {np.mean([((p[m] >= 0.5) == yt[m]).mean() for p in base]):.3f}")

    # 3) whole source hosts held out, pooled
    oof, folds = np.zeros(len(y)), []
    for tr2, te2 in GroupKFold(5).split(X, y, df["Src IP"]):
        oof[te2] = fit_predict(df, X, y, tr2, te2, 0)
        pred = oof[te2] >= 0.5
        folds.append({"largest held-out host": df["Src IP"].iloc[te2].value_counts().index[0], "flows": len(te2),
                      "attack share": round(y[te2].mean(), 3), "accuracy": round((pred == y[te2]).mean(), 3)})
    rows["GNN, source hosts never seen (pooled)"] = result(y, oof)
    print("\n3. new hosts only, per fold:\n" + pd.DataFrame(folds).to_string(index=False))

    # 4) what is it using?
    rng = np.random.default_rng(0)
    rows["GNN, flow features erased (structure only)"] = mean_result(
        yt, [fit_predict(df, np.zeros_like(X), y, tr, te, s) for s in SEEDS])
    rewired = df.copy()
    rewired["Src Device"] = rng.permutation(df["Src Device"].to_numpy())
    rewired["Dst Device"] = rng.permutation(df["Dst Device"].to_numpy())
    rows["GNN, graph rewired at random (flow features only)"] = mean_result(
        yt, [fit_predict(rewired, X, y, tr, te, s) for s in SEEDS])
    rows["GNN, degree features erased"] = mean_result(
        yt, [fit_predict(df, X, y, tr, te, s, zero_x=True) for s in SEEDS])

    # 5) fewer labels
    for frac in (0.01, 0.05, 0.25):
        ps = []
        for s in SEEDS:
            r = np.random.default_rng(s)
            lab = np.r_[[i for c in (0, 1) for i in r.choice(np.flatnonzero(y[tr] == c),
                                                             size=max(3, int(frac * (y[tr] == c).sum())), replace=False)]]
            ps.append(fit_predict(df, X, y, tr, te, s, labelled=lab))
        rows[f"GNN, {int(frac * 100)}% of training labels"] = mean_result(yt, ps)

    # 6) time gap
    tr_gap = np.flatnonzero(rank < 0.4)
    rows["GNN, earliest 40% trains (gap before test)"] = mean_result(
        yt, [fit_predict(df, X, y, tr_gap, te, s) for s in SEEDS])

    # 7) shuffled labels
    ps = []
    for s in SEEDS:
        fake = y.copy()
        fake[tr] = np.random.default_rng(s).permutation(y[tr])
        ps.append(fit_predict(df, X, fake, tr, te, s))
    rows["GNN, SHUFFLED training labels"] = mean_result(yt, ps)

    # 8) how easy is the test?
    raw = df[NUMERIC].astype(float)
    for depth in (1, 3):
        t = DecisionTreeClassifier(max_depth=depth, class_weight="balanced", random_state=SEED).fit(raw.iloc[tr], y[tr])
        rows[f"Decision tree, depth {depth}"] = {k: round(v, 3) for k, v in result(yt, t.predict_proba(raw.iloc[te])[:, 1]).items()}
        if depth == 1:
            print("\n8. the single best rule:\n" + export_text(t, feature_names=list(raw.columns), decimals=1))

    table = pd.DataFrame(rows).T
    print("\n" + table.to_string())
    table.to_csv("results_insdn_5k/overfit_check.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../insdn_data")
