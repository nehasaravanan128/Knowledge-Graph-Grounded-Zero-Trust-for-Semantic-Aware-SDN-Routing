"""Device identity for the Knowledge Graph: an IP address is not a device.

With DHCP the same IP is handed to different machines over time. If the graph keys devices
by IP, a new user who receives a malicious user's old address inherits that user's history
and gets blocked. So graph nodes are keyed by a Device ID = IP + lease session:

  - If a DHCP lease log is available (columns ip, client, start, end), every flow is matched to
    the lease that covered it: Device ID = "<ip>#<client>". This is the reliable way.
  - Otherwise a new session is started when the IP has been silent for longer than one lease
    period (default 24 h): after that gap the address may belong to someone else.
    Device ID = "<ip>#<n>" for the n-th session of that IP.

Cold start: a device with no history yet gets a NEUTRAL trust prior (0.5), not the IP's past.
Device trust is a time-decayed average that is pulled towards the prior until enough flows
have been seen, so one bad flow does not condemn a new device and old behaviour fades.
"""
import numpy as np
import pandas as pd

LEASE_GAP = pd.Timedelta("24h")   # IP silent this long -> may have been reassigned
MIN_HISTORY = 5                   # fewer earlier flows than this in the session = cold start
PRIOR_TRUST = 0.5                 # neutral trust for an unknown device
PRIOR_WEIGHT = 3.0                # how many flows' worth of evidence the prior is worth
HALF_LIFE = pd.Timedelta("6h")    # older flows count half as much every 6 hours
PROBATION_MIN_TRUST = 0.2         # cold devices below this are confidently malicious: still blocked


def assign_device_ids(df, lease_gap=LEASE_GAP, leases=None):
    """Adds "Src Device" and "Dst Device" columns (IP + lease session) to a copy of df."""
    df = df.copy()
    if leases is not None:
        for role in ["Src", "Dst"]:
            df[f"{role} Device"] = _match_leases(df[f"{role} IP"], df["Timestamp"], leases)
        return df

    # One timeline per IP, whether it appears as source or destination
    ev = pd.DataFrame({
        "ip": np.r_[df["Src IP"].to_numpy(), df["Dst IP"].to_numpy()],
        "ts": np.r_[df["Timestamp"].to_numpy(), df["Timestamp"].to_numpy()],
        "row": np.r_[np.arange(len(df)), np.arange(len(df))],
        "role": ["Src"] * len(df) + ["Dst"] * len(df),
    }).sort_values(["ip", "ts"], kind="stable")
    new_session = ev.groupby("ip")["ts"].diff() > lease_gap
    ev["session"] = new_session.astype(int).groupby(ev["ip"]).cumsum()
    ev["device"] = ev["ip"].astype(str) + "#" + ev["session"].astype(str)
    for role in ["Src", "Dst"]:
        part = ev[ev["role"] == role].sort_values("row")
        df[f"{role} Device"] = part["device"].to_numpy()
    return df


def _match_leases(ips, times, leases):
    """Device ID from a DHCP lease log: the client holding that IP at that time."""
    out = ips.astype(str) + "#unleased"
    for lease in leases.itertuples(index=False):
        hit = (ips == lease.ip) & (times >= lease.start) & (times < lease.end)
        out[hit] = f"{lease.ip}#{lease.client}"
    return out


def add_history(df):
    """Src_History = flows this device sent earlier in its session; Cold_Start if below MIN_HISTORY."""
    df = df.copy()
    order = df.sort_values("Timestamp", kind="stable").index
    df.loc[order, "Src_History"] = df.loc[order].groupby("Src Device").cumcount().to_numpy()
    df["Src_History"] = df["Src_History"].astype(int)
    df["Cold_Start"] = df["Src_History"] < MIN_HISTORY
    return df


def device_trust(flows, now=None):
    """Trust of one device from its flows (columns Timestamp, Trust_Score).

    Time-decayed average of flow trust, smoothed towards the neutral prior:
        trust = (PRIOR_WEIGHT * 0.5 + sum(w_i * t_i)) / (PRIOR_WEIGHT + sum(w_i)),
        w_i   = 0.5 ** (age_i / HALF_LIFE)
    A device with no flows gets exactly 0.5. Recent behaviour outweighs old behaviour.
    """
    if len(flows) == 0:
        return PRIOR_TRUST
    now = flows["Timestamp"].max() if now is None else now
    age = (now - flows["Timestamp"]) / HALF_LIFE
    w = np.power(0.5, age.to_numpy(float))
    t = flows["Trust_Score"].to_numpy(float)
    return float((PRIOR_WEIGHT * PRIOR_TRUST + (w * t).sum()) / (PRIOR_WEIGHT + w.sum()))
