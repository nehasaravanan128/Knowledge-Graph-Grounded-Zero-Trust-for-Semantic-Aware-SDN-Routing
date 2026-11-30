"""Is the GNN's past -> future score on InSDN real? Same model and recipe as gnn_insdn.py.

    ~/kgzt-venv/bin/python gnn_sanity_check.py ../insdn_data          (run inside WSL)

  1. seeds        repeat the published test with 5 training seeds
  2. no peeking   the published test scores future flows in a graph holding ALL future flows.
                  Here each 150-flow batch is scored in a graph of only past + that batch.
  3. shuffled     train on randomly shuffled labels. A real model must collapse to chance on
                  ranking (AUC near 0.5); a high score would mean something is leaking.
  4. seen vs new  score separately the future flows whose source device was in the training
                  period and those whose source device is new.
  5. baselines    what trivial answers would score on this test period.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "live_demo"))
from gnn import GNNTrust, build_graph  # noqa: E402
from identity import assign_device_ids  # noqa: E402
from trust_model import SEED, flow_features, is_attack, load_insdn, metrics  # noqa: E402

warnings.filterwarnings("ignore")
internal = lambda name: str(name).startswith("192.168.")


def graph(df, X, y=None):
    return build_graph(df["Src Device"].tolist(), df["Dst Device"].tolist(), X, internal, y=y)


def score(y, p):
    m = metrics(y, p)
    pred = p >= 0.5
    m["false_alarm_rate"] = float(pred[y == 0].mean())
    m["errors"] = int((pred != y).sum())
    return m


def main(data_dir):
    df = assign_device_ids(load_insdn(data_dir)).sample(n=5000, random_state=SEED)
    df = df.sort_values("Timestamp", kind="stable").reset_index(drop=True)
    y = is_attack(df["Label"])
    X = flow_features(df).to_numpy(np.float32)
    cut = int(len(df) * 0.7)
    tr, te = np.arange(cut), np.arange(cut, len(df))
    yt = y[te]
    print(f"train {len(tr)} flows ({y[tr].mean():.1%} attack), test {len(te)} future flows ({yt.mean():.1%} attack)")
    print(f"train period ends {df['Timestamp'].iloc[cut - 1]}, test runs to {df['Timestamp'].iloc[-1]}")
    print(f"test labels: {df['Label'].iloc[te].value_counts().to_dict()}")

    rows = {"baseline: call everything normal": score(yt, np.zeros(len(te))),
            "baseline: call everything attack": score(yt, np.ones(len(te)))}

    runs, strict = [], []
    full = graph(df, X)
    for seed in range(5):
        model = GNNTrust(seed=seed).fit([graph(df.iloc[tr], X[tr], y=y[tr])])
        p = model.predict(full)[te]
        runs.append(score(yt, p))
        # no peeking: score each batch in a graph of the past + that batch only
        q = np.zeros(len(te))
        for start in range(0, len(te), 150):
            end = cut + start + 150
            q[start:start + 150] = model.predict(graph(df.iloc[:end], X[:end]))[cut + start:end]
        strict.append(score(yt, q))
        if seed == 0:
            first_p, first_q = p, q
        print(f"  seed {seed}: F1 {runs[-1]['f1']:.3f} errors {runs[-1]['errors']} | "
              f"no peeking F1 {strict[-1]['f1']:.3f} errors {strict[-1]['errors']}", flush=True)
    rows["GNN, published test (mean of 5 seeds)"] = pd.DataFrame(runs).mean().to_dict()
    rows["GNN, no peeking (mean of 5 seeds)"] = pd.DataFrame(strict).mean().to_dict()

    # shuffled labels
    rng = np.random.default_rng(0)
    shuffled = []
    for seed in range(3):
        fake = rng.permutation(y[tr])
        model = GNNTrust(seed=seed).fit([graph(df.iloc[tr], X[tr], y=fake)])
        shuffled.append(score(yt, model.predict(full)[te]))
    rows["GNN, SHUFFLED training labels (mean of 3)"] = pd.DataFrame(shuffled).mean().to_dict()

    table = pd.DataFrame(rows).T.round(3)
    print("\n" + table.to_string())
    print("\nacross seeds, F1 min-max: published "
          f"{min(r['f1'] for r in runs):.3f}-{max(r['f1'] for r in runs):.3f}, no peeking "
          f"{min(r['f1'] for r in strict):.3f}-{max(r['f1'] for r in strict):.3f}")

    # seen vs new source devices in the test period (seed 0, no-peeking scores)
    seen_devices = set(df["Src Device"].iloc[tr])
    seen = df["Src Device"].iloc[te].isin(seen_devices).to_numpy()
    print(f"\nfuture flows from a source device seen in training: {seen.mean():.1%}")
    for name, mask in (("seen source", seen), ("new source", ~seen)):
        if mask.sum():
            pred = first_q[mask] >= 0.5
            print(f"  {name}: {mask.sum()} flows, {yt[mask].mean():.1%} attack, accuracy {(pred == yt[mask]).mean():.3f}")
    table.to_csv("results_insdn_5k/gnn_sanity_check.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../insdn_data")
