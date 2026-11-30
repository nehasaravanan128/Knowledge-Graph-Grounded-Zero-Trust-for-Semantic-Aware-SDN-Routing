"""Self-supervised pre-training for the trust models, evaluated on InSDN.

    ~/kgzt-venv/bin/python ssl_insdn.py ../insdn_data          (run inside WSL)

Idea: labelled flows are scarce on a real network, unlabelled traffic is not. So each model is
first pre-trained WITHOUT labels on a large pool of unlabelled InSDN flows, then fine-tuned on a
few labelled ones, and compared with the same model trained from scratch.

  MLP  pre-training = masked feature modelling: hide 30% of a flow's 33 features, reconstruct them.
  GNN  pre-training = masked edge modelling: hide 30% of the flows (edges) in the graph and
       reconstruct each hidden flow's features from its two endpoints' learned representations,
       so the encoder must learn what the graph around a connection says about it.

No leakage: the pre-training pool holds only traffic from BEFORE the test period (what a deployed
system would have), never a label, and, for the unseen-device test, none of the held-out hosts.

Tests (same 5,000-flow sample as the other InSDN results):
  1. past -> future, with 2%, 5%, 10% and 100% of the training labels, 5 seeds each

Fine-tuning a pre-trained model is two-stage (linear probe, then a gentle full fine-tune); an
earlier single-stage version over-wrote the pre-training (results kept as *_v1 files).
  2. devices never seen in training (whole source hosts held out), 100% labels
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "live_demo"))
from gnn import EdgeGNN, build_graph  # noqa: E402
from identity import assign_device_ids  # noqa: E402
from torch_geometric.utils import scatter  # noqa: E402
from trust_model import SEED, flow_features, is_attack, load_insdn, metrics  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(8)
POOL_N = 40000          # unlabelled flows used for pre-training
MASK = 0.3              # share of features (MLP) or edges (GNN) hidden during pre-training
FRACTIONS = [0.02, 0.05, 0.10, 1.0]
SEEDS = [0, 1, 2, 3, 4]
internal = lambda name: str(name).startswith("192.168.")


# ── MLP: encoder + reconstruction decoder + classifier head ─────────────────────────────
class FlowNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, d))
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        return self.head(self.enc(x)).squeeze(-1)


def pretrain_flow(net, X, seed, epochs=25, bs=512):
    """Masked feature modelling on unlabelled flows."""
    g = torch.Generator().manual_seed(seed)
    X = torch.tensor(X)
    opt = torch.optim.Adam(list(net.enc.parameters()) + list(net.dec.parameters()), lr=1e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(X), generator=g).split(bs):
            x = X[idx]
            m = (torch.rand(x.shape, generator=g) < MASK).float()
            rec = net.dec(net.enc(x * (1 - m)))
            loss = (((rec - x) ** 2) * m).sum() / m.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def balanced_bce(logit, y):
    pos = y.mean().clamp(0.01, 0.99)
    w = torch.where(y > 0.5, 0.5 / pos, 0.5 / (1 - pos))
    return nn.functional.binary_cross_entropy_with_logits(logit, y, weight=w)


def _train(params, loss_fn, steps, lr):
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
    for _ in range(steps):
        loss = loss_fn()
        opt.zero_grad()
        loss.backward()
        opt.step()


def finetune_flow(net, X, y, pretrained, steps=400):
    """Scratch: train everything. Pre-trained: linear probe first (encoder frozen), then a gentle
    full fine-tune at a 10x lower rate, so the few labels refine the pre-trained encoder
    instead of overwriting it (LP-FT)."""
    X, y = torch.tensor(X), torch.tensor(y, dtype=torch.float32)
    loss_fn = lambda: balanced_bce(net(X), y)
    if pretrained:
        _train(net.head.parameters(), loss_fn, 200, 3e-3)
        _train(net.parameters(), loss_fn, steps // 2, 1e-4)
    else:
        _train(net.parameters(), loss_fn, steps, 1e-3)
    return net


@torch.no_grad()
def predict_flow(net, X):
    return torch.sigmoid(net(torch.tensor(X))).numpy()


# ── GNN: the controller's EdgeGNN, plus masked-edge pre-training ─────────────────────────
def node_embed(m, data, edge_attr):
    """The EdgeGNN encoder up to the node representations (same steps as EdgeGNN.forward)."""
    ei, n = data.edge_index, data.num_nodes
    e = m.edge_enc(edge_attr)
    out_mean = scatter(e, ei[0], dim=0, dim_size=n, reduce="mean")
    in_mean = scatter(e, ei[1], dim=0, dim_size=n, reduce="mean")
    h = torch.relu(m.node_in(torch.cat([data.x, out_mean, in_mean], 1)))
    both = torch.cat([ei, ei.flip(0)], 1)
    h = torch.relu(m.conv1(h, both)) + h
    return torch.relu(m.conv2(h, both)) + h


def pretrain_gnn(model, data, seed, epochs=150):
    """Masked edge modelling: rebuild hidden flows' features from their endpoints."""
    g = torch.Generator().manual_seed(seed)
    d = data.edge_attr.shape[1] - 1
    dec = nn.Sequential(nn.Linear(2 * model.conv2.out_channels, 64), nn.ReLU(), nn.Linear(64, d))
    params = [p for name, p in model.named_parameters() if not name.startswith("head")]
    opt = torch.optim.Adam(params + list(dec.parameters()), lr=3e-3)
    src, dst = data.edge_index
    for _ in range(epochs):
        hide = torch.rand(data.n_flow, generator=g) < MASK
        attr = data.edge_attr.clone()
        attr[:data.n_flow][hide, :-1] = 0.0
        h = node_embed(model, data, attr)
        s, t = src[:data.n_flow][hide], dst[:data.n_flow][hide]
        rec = dec(torch.cat([h[s], h[t]], 1))
        loss = ((rec - data.edge_attr[:data.n_flow][hide, :-1]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def finetune_gnn(model, data, pretrained, epochs=150):
    """Same recipe as finetune_flow: LP-FT for the pre-trained model."""
    m = data.flow_mask
    model.train()
    loss_fn = lambda: balanced_bce(model(data)[m], data.y[m])
    if pretrained:
        _train(model.head.parameters(), loss_fn, 150, 3e-3)
        _train(model.parameters(), loss_fn, epochs // 2, 3e-4)
    else:
        _train(model.parameters(), loss_fn, epochs, 3e-3)
    return model


@torch.no_grad()
def predict_gnn(model, data):
    model.eval()
    return torch.sigmoid(model(data)).numpy()


def graph(df, Xs, y=None, mask=None):
    return build_graph(df["Src Device"].tolist(), df["Dst Device"].tolist(), Xs, internal, y=y, mask=mask)


# ── experiment plumbing ─────────────────────────────────────────────────────────────────
def labelled_subset(y_train, frac, seed):
    """Stratified pick of training labels, at least 3 of each class."""
    rng = np.random.default_rng(seed)
    pick = []
    for cls in (0, 1):
        idx = np.flatnonzero(y_train == cls)
        k = max(3, int(round(frac * len(idx))))
        pick += list(rng.choice(idx, size=min(k, len(idx)), replace=False))
    return np.array(sorted(pick))


def run_models(sample, Xs, y, tr, te, pool_df, Xpool, frac, seed):
    """Train 4 models (MLP/GNN x scratch/self-supervised) on labelled part of tr, score te."""
    lab = tr[labelled_subset(y[tr], frac, seed)]
    out = {}
    for ssl in (False, True):
        torch.manual_seed(seed)
        net = FlowNet(Xs.shape[1])
        if ssl:
            pretrain_flow(net, Xpool, seed)
        finetune_flow(net, Xs[lab], y[lab], ssl)
        out[f"MLP {'self-supervised' if ssl else 'scratch'}"] = predict_flow(net, Xs[te])

        torch.manual_seed(seed)
        model = EdgeGNN(7, Xs.shape[1] + 1, 64)
        if ssl:
            pretrain_gnn(model, graph(pool_df, Xpool), seed)
        mask = np.isin(tr, lab)                          # train graph: all train flows, few labels
        finetune_gnn(model, graph(sample.iloc[tr], Xs[tr], y=y[tr], mask=mask), ssl)
        out[f"GNN {'self-supervised' if ssl else 'scratch'}"] = predict_gnn(model, graph(sample, Xs))[te]
    return out


def main(data_dir):
    full = assign_device_ids(load_insdn(data_dir))
    full["orig"] = np.arange(len(full))
    sample = full.sample(n=5000, random_state=SEED).sort_values("Timestamp", kind="stable").reset_index(drop=True)
    y = is_attack(sample["Label"])
    cut = int(len(sample) * 0.7)
    tr, te = np.arange(cut), np.arange(cut, len(sample))
    t_cut = sample["Timestamp"].iloc[cut - 1]

    # unlabelled pre-training pool: traffic up to the end of the training period only
    past = full[(full["Timestamp"] <= t_cut) & ~full["orig"].isin(sample["orig"].iloc[te])]
    pool = past.sample(n=min(POOL_N, len(past)), random_state=SEED)
    Fpool = flow_features(pool).to_numpy(np.float32)
    mu, sd = Fpool.mean(0), Fpool.std(0) + 1e-6
    Xpool = ((Fpool - mu) / sd).astype(np.float32)
    Xs = ((flow_features(sample).to_numpy(np.float32) - mu) / sd).astype(np.float32)
    print(f"sample 5,000 flows ({y.mean():.1%} attack); train {len(tr)} / future test {len(te)}; "
          f"unlabelled pre-training pool {len(pool):,} past flows")

    # 1) past -> future, label efficiency
    rows = []
    for frac in FRACTIONS:
        for seed in SEEDS:
            scores = run_models(sample, Xs, y, tr, te, pool, Xpool, frac, seed)
            for model, p in scores.items():
                m = metrics(y[te], p)
                m["false_alarm_rate"] = float((p[y[te] == 0] >= 0.5).mean())
                rows.append({"labels": f"{int(frac * 100)}%", "seed": seed, "model": model, **m})
            print(f"  labels {int(frac * 100):>3}% seed {seed}: " + ", ".join(
                f"{k} F1 {metrics(y[te], v)['f1']:.3f}" for k, v in scores.items()), flush=True)
    res = pd.DataFrame(rows)
    out = Path("results_insdn_5k")
    out.mkdir(exist_ok=True)
    res.to_csv(out / "ssl_label_efficiency_runs.csv", index=False)
    summary = (res.groupby(["labels", "model"])[["f1", "precision", "recall", "false_alarm_rate", "roc_auc"]]
               .agg(["mean", "std"]).round(3))
    order = {f"{int(f * 100)}%": i for i, f in enumerate(FRACTIONS)}
    summary = summary.sort_index(key=lambda idx: idx.map(lambda v: order.get(v, v)) if idx.name == "labels" else idx)
    print(f"\nPast -> future, mean (std) over {len(SEEDS)} seeds:\n" + summary.to_string())
    summary.to_csv(out / "ssl_label_efficiency.csv")

    # 2) unseen devices, 100% labels; pre-training pool excludes the held-out hosts
    hosts = []
    for tr2, te2 in GroupKFold(5).split(Xs, y, sample["Src IP"]):
        held = set(sample["Src IP"].iloc[te2])
        pool2 = pool[~pool["Src IP"].isin(held)]
        Xpool2 = ((flow_features(pool2).to_numpy(np.float32) - mu) / sd).astype(np.float32)
        scores = run_models(sample, Xs, y, tr2, te2, pool2, Xpool2, 1.0, 0)
        yt = y[te2]
        for model, p in scores.items():
            pred = p >= 0.5
            hosts.append({"largest held-out host": sample["Src IP"].iloc[te2].value_counts().index[0],
                          "model": model,
                          "attack_recall": round(float(pred[yt == 1].mean()), 3) if yt.any() else np.nan,
                          "false_alarm_rate": round(float(pred[yt == 0].mean()), 3) if (yt == 0).any() else np.nan})
    hosts = pd.DataFrame(hosts)
    print("\nUnseen devices (100% labels):\n" + hosts.pivot(index="largest held-out host", columns="model",
                                                           values=["attack_recall", "false_alarm_rate"]).to_string())
    hosts.to_csv(out / "ssl_unseen_devices.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../insdn_data")
