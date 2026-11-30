"""Compare the ablation runs (output/ablation_<config>_r<n>.txt + their audit logs).

    python summarize_ablation.py
        -> prints mean (min-max) per configuration over all repeats
        -> writes output/ablation_runs.csv (one row per run) and output/ablation_summary.csv (averages)
"""
import csv
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from network_plan import HOSTS, ROLES_BENIGN

OUT = Path(__file__).parent / "output"
CONFIGS = ["off", "rules_only", "no_graph", "no_rules", "full", "gnn_no_rules", "gnn"]
LABEL = {"off": "No security", "rules_only": "Rules only", "no_graph": "Learned, flow only",
         "no_rules": "Learned + KG", "full": "Full system",
         "gnn_no_rules": "GNN only", "gnn": "GNN + rules"}
BENIGN_HOSTS = {n for n, v in HOSTS.items() if v[3] in ROLES_BENIGN}
# (the demo's nmap count is left out: it scans ports 1-700 and the db listens on 3306,
#  so it reads 0 even with no security and measures nothing)
METRICS = {
    "insider still reaches db (of 3)": (r"after:\s+insider can reach db:3306 -> (\d+)", int),
    "brute force getting through (of 5)": (r"attempts now getting through: (\d+)", int),
    "customers served during flood (of 5)": (r"customer1 web ok (\d+)/5", int),
    "newpc web on reused IP (of 5)": (r"newpc web requests ok: (\d+)/5", int),
    "legitimate requests ok %": (r"LEGITIMATE USERS: \d+/\d+ requests succeeded \(([\d.]+)%\)", float),
}


def summarize_run(txt_path, audit_path):
    txt = txt_path.read_text(errors="replace")
    row = {}
    for name, (pattern, cast) in METRICS.items():
        m = re.search(pattern, txt)
        row[name] = cast(m.group(1)) if m else None
    blocks, benign_blocked, panics = Counter(), 0, 0
    if audit_path is not None:
        with open(audit_path) as f:
            for a in csv.DictReader(f):
                panics += a["path"] == "GNN-PANIC" and a["openflow_action"].startswith("fell back")
                if a["path"] in ("BLOCKED", "QUARANTINE"):
                    blocks["behaviour rule" if a["policy"] == "7" else
                           "quarantine" if a["path"] == "QUARANTINE" else "trust score"] += 1
                    benign_blocked += a["path"] == "BLOCKED" and a["host"] in BENIGN_HOSTS
    total = sum(blocks.values())
    row["legitimate flows blocked"] = benign_blocked
    row["GNN panics caught by guard"] = panics
    row["blocks by behaviour rules %"] = round(100 * blocks["behaviour rule"] / total, 1) if total else None
    return row


def fmt(values):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    m = mean(values)
    s = f"{m:.1f}" if isinstance(values[0], float) or m != int(m) else f"{int(m)}"
    return s if min(values) == max(values) else f"{s} ({min(values):g}-{max(values):g})"


if __name__ == "__main__":
    runs = []
    for c in CONFIGS:
        # exact names: "gnn" must not pick up "gnn_no_rules" files (or ablation_gnn_run.txt)
        txts = sorted((p for p in OUT.glob("ablation_*.txt") if re.fullmatch(rf"ablation_{c}_r(\d+)", p.stem)),
                      key=lambda p: int(p.stem.rsplit("_r", 1)[1]))
        audits = sorted(p for p in OUT.glob("audit_log_enforce_*.csv")       # one per run, in time order
                        if re.fullmatch(rf"audit_log_enforce_{c}_\d{{8}}_\d{{6}}", p.stem))
        for i, t in enumerate(txts):
            row = summarize_run(t, audits[i] if i < len(audits) else None)
            runs.append({"configuration": LABEL[c], "run": i + 1, **row})
    with open(OUT / "ablation_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0]))
        w.writeheader()
        w.writerows(runs)

    metrics = [k for k in runs[0] if k not in ("configuration", "run")]
    present = [c for c in CONFIGS if any(r["configuration"] == LABEL[c] for r in runs)]
    summary = []
    for k in metrics:
        summary.append({"metric": k, **{LABEL[c]: fmt([r[k] for r in runs if r["configuration"] == LABEL[c]])
                                        for c in present}})
    with open(OUT / "ablation_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    n = {c: sum(r["configuration"] == LABEL[c] for r in runs) for c in present}
    print(f"{'mean (min-max)':38s}" + "".join(f"{LABEL[c] + f' n={n[c]}':>22s}" for c in present))
    for s in summary:
        print(f"{s['metric']:38s}" + "".join(f"{s[LABEL[c]]:>22s}" for c in present))
