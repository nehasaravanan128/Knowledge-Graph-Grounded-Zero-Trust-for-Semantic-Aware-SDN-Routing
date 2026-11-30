"""Make a small SYNTHETIC demo dataset in the InSDN format for kg_builder.py.

Writes demo_data/Normal_data.csv, demo_data/OVS.csv and demo_data/metasploitable-2.csv
with the same column names InSDN uses. The traffic is invented (not real captures) and is
designed so every tag, policy and rule type in kg_builder.py shows up at least once.

    python make_demo_data.py          # same files every time (fixed random seed)
"""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
OUT = Path(__file__).parent / "demo_data"

# ---- the demo network --------------------------------------------------------------
WORKSTATIONS = [f"192.168.20.{i}" for i in range(10, 31)]   # office PCs
DNS_SERVER = "192.168.20.2"
DB_SERVER = "192.168.20.50"          # MySQL, port 3306
SSH_SERVER = "192.168.20.60"         # SSH, port 22
WEB_SERVER = "192.168.3.130"         # public web server
FILE_SERVER = "192.168.20.70"        # SMB, port 445
INSIDER = "192.168.20.30"            # an office PC that turns malicious


def ext_ips(n):
    """Random public-looking IP addresses."""
    return [f"{rng.integers(11, 223)}.{rng.integers(0, 255)}.{rng.integers(0, 255)}.{rng.integers(1, 254)}"
            for _ in range(n)]


def flows(n, src, dst, dport, label, proto=6, *, fwd=(5, 30), bwd=(4, 30), dur=(20_000, 2_000_000),
          bytes_per_pkt=(60, 1200), syn=(0, 1), rst=(0, 1), urg=0, psh=(0, 2), fin=(0, 1),
          iat_std=(500, 50_000), idle=(1_000, 100_000), pkt_std=(50, 400), fwd_pkt_std=None,
          win_fwd=(8192, 65535), win_bwd=(8192, 65535), act_frac=(0.4, 0.9), pps=None, bps=None):
    """n flows with values drawn from the given ranges (a tuple = uniform range, a number = fixed)."""
    def r(v, integer=False):
        if isinstance(v, tuple):
            x = rng.uniform(v[0], v[1], n)
            return np.round(x).astype(int) if integer else x
        return np.full(n, v)
    pick = lambda v: rng.choice(v, n) if isinstance(v, list) else np.full(n, v, dtype=object)
    f, b = r(fwd, True), r(bwd, True)
    d = r(dur)
    tot = f + b
    fwd_len = np.round(f * r(bytes_per_pkt)).astype(int)
    df = pd.DataFrame({
        "Flow ID": "", "Src IP": pick(src), "Src Port": rng.integers(1025, 65535, n), "Dst IP": pick(dst),
        "Dst Port": pick(dport).astype(int), "Protocol": proto,
        "Timestamp": pd.Timestamp("2026-09-01 09:00") + pd.to_timedelta(np.sort(rng.uniform(0, 8 * 3600, n)), "s"),
        "Flow Duration": np.round(d).astype(int),
        "Tot Fwd Pkts": f, "Tot Bwd Pkts": b, "TotLen Fwd Pkts": fwd_len,
        "Flow Byts/s": r(bps) if bps is not None else (fwd_len * 2) / (d / 1e6),
        "Flow Pkts/s": r(pps) if pps is not None else tot / (d / 1e6),
        "Flow IAT Std": r(iat_std), "Idle Mean": r(idle),
        "Fwd Pkt Len Std": r(fwd_pkt_std if fwd_pkt_std is not None else pkt_std),
        "Pkt Len Std": r(pkt_std),
        "SYN Flag Cnt": r(syn, True), "RST Flag Cnt": r(rst, True), "URG Flag Cnt": r(urg, True),
        "PSH Flag Cnt": r(psh, True), "FIN Flag Cnt": r(fin, True),
        "Init Fwd Win Byts": r(win_fwd, True), "Init Bwd Win Byts": r(win_bwd, True),
        "Fwd Act Data Pkts": np.round(f * r(act_frac)).astype(int),
        "Label": label,
    })
    return df


# ---- Normal_data.csv: everyday office traffic (2,000 flows) -------------------------------
normal = pd.concat([
    flows(900, WORKSTATIONS, ext_ips(150), [443, 80], "Normal"),                      # browsing
    flows(350, WORKSTATIONS, DNS_SERVER, 53, "Normal", proto=17, fwd=(1, 2), bwd=(1, 2),
          dur=(500, 30_000), win_fwd=-1, win_bwd=-1, syn=0, psh=0, fin=0),           # DNS lookups
    flows(200, WORKSTATIONS, DB_SERVER, 3306, "Normal"),                              # internal app -> database
    flows(150, WORKSTATIONS, SSH_SERVER, 22, "Normal"),                               # admins using SSH
    flows(150, ext_ips(120), WEB_SERVER, [443, 80], "Normal"),                         # customers on the website
    flows(100, WORKSTATIONS, FILE_SERVER, 445, "Normal"),                             # file shares
    # Borderline but legitimate: a monitoring agent / backup job. Fast, regular, bulky -> several
    # penalties fire, so trust lands in the 0.4-0.69 "FLAG" band. Layer 4 then decides by target:
    flows(50, WORKSTATIONS, ext_ips(10), 443, "Normal", iat_std=(1, 8), idle=(10, 90), bps=(2e6, 9e6),
          win_fwd=0, win_bwd=0),                                                      # -> web: rescued to ALLOW
    flows(50, WORKSTATIONS, "192.168.20.80", 9100, "Normal", iat_std=(1, 8), idle=(10, 90), bps=(2e6, 9e6),
          win_fwd=0, win_bwd=0),                                                      # -> unknown port: FLAG
    flows(50, WORKSTATIONS, FILE_SERVER, 445, "Normal", iat_std=(1, 8), idle=(10, 90), bps=(2e6, 9e6),
          win_fwd=0, win_bwd=0),                                                      # -> file share (HIGH): DENY
], ignore_index=True)

# ---- OVS.csv: attacks on the network itself (2,000 flows) -----------------------------------
ovs = pd.concat([
    # DDoS: many spoofed sources flood the web server, no replies, huge packet rate
    flows(800, ext_ips(600), WEB_SERVER, 80, "DDoS", fwd=(50, 400), bwd=0, dur=(1_000, 20_000),
          pps=(5_000, 80_000), syn=(6, 40), iat_std=(0, 5), idle=0, pkt_std=0, win_bwd=0, act_frac=0),
    # DoS: one external host hammers the web server (gets replies, so not one-sided)
    flows(500, "203.0.113.66", WEB_SERVER, 80, "DoS", fwd=(20, 80), bwd=(1, 5), dur=(50_000, 500_000)),
    # Probe: port scan of the database server from outside (tiny, slow flows)
    flows(500, "198.51.100.23", DB_SERVER, list(range(1, 1024)), "Probe", fwd=(1, 2), bwd=(0, 1),
          dur=(100, 5_000), pps=(50, 800), syn=1, act_frac=0, win_bwd=0),
    # Insider: an office PC starts scanning internal hosts
    flows(200, INSIDER, [DB_SERVER, SSH_SERVER, FILE_SERVER], list(range(1, 1024)), "Probe", fwd=(1, 2),
          bwd=(0, 1), dur=(100, 5_000), pps=(50, 800), syn=1, act_frac=0, win_bwd=0),
], ignore_index=True)

# ---- metasploitable-2.csv: attacks on hosts (2,000 flows) -----------------------------------
meta = pd.concat([
    # Brute force: password guessing on SSH, connections keep getting reset
    flows(500, "185.220.101.7", SSH_SERVER, 22, "BFA", rst=(6, 20), fwd=(8, 20), bwd=(6, 15)),
    # External database access: an outsider connects straight to MySQL
    flows(300, ext_ips(40), DB_SERVER, 3306, "U2R"),
    # Telnet: legacy remote login (passwords in clear text)
    flows(300, ext_ips(30), WEB_SERVER, 23, "U2R"),
    # Data burst / exfiltration: huge transfer in under 1 ms
    flows(300, WORKSTATIONS[:3], ext_ips(5), 8443, "Web-Attack", dur=(200, 900), fwd=(20, 60),
          bytes_per_pkt=(1000, 1400)),
    # Botnet: perfectly regular, identical packets to a command-and-control server
    flows(300, WORKSTATIONS[3:6], "45.33.32.156", 6667, "BOTNET", fwd=(15, 60), bwd=(5, 20),
          fwd_pkt_std=0, pkt_std=(0, 5), iat_std=(0, 8)),
    # Ordinary-looking web attacks (no special behaviour; caught by trust only)
    flows(300, ext_ips(50), WEB_SERVER, [80, 443], "Web-Attack"),
], ignore_index=True)

OUT.mkdir(exist_ok=True)
for name, d in [("Normal_data.csv", normal), ("OVS.csv", ovs), ("metasploitable-2.csv", meta)]:
    d = d.sort_values("Timestamp").reset_index(drop=True)
    d["Flow ID"] = d["Src IP"] + "-" + d["Dst IP"] + "-" + d["Src Port"].astype(str) + "-" + \
        d["Dst Port"].astype(str) + "-" + d["Protocol"].astype(str)
    d["Timestamp"] = d["Timestamp"].dt.strftime("%d/%m/%Y %I:%M:%S %p")
    d.to_csv(OUT / name, index=False)
    print(f"{name}: {len(d):,} flows  {d['Label'].value_counts().to_dict()}")
