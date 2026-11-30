"""Layers 3-5 for the live network, independent of OpenFlow so they can be tested on their own.

  flow_features()    Layer 1: what one flow (5-tuple, from switch counters) looks like
  graph_context()    Layer 2: what the Knowledge Graph says around it (fan-out, fan-in, spoofing)
  TrustModel         Layer 3: learned P(attack) -> trust (rule fallback until a model is trained)
  DeviceTrust        Layer 3: per-device trust, time-decayed, neutral prior for cold starts
  semantic_tags()    Layer 4: service, sensitivity, behaviour
  decide()           Layer 5: the ordered policy table from the slides, plus Policy 9 probation

A device is IP + MAC ("192.168.20.30@00:00:00:00:20:30"), so a new machine that is handed a
previously malicious IP by DHCP is a different device and starts from the neutral prior.
"""
import math
from collections import defaultdict
from pathlib import Path

from network_plan import INTERNAL_PREFIX

WINDOW = 10.0            # seconds of history the graph context looks at
MAC_WINDOW = 30.0        # window for "how many IPs has this MAC used"
SERVICES = {"web": {80, 443, 8080}, "remote": {22, 23, 3389}, "file": {21, 445},
            "db": {3306, 5432, 1433}, "email": {25, 110, 143}, "dns": {53}}
SENSITIVITY = {"db": "HIGH", "remote": "HIGH", "file": "HIGH", "email": "MEDIUM",
               "dns": "MEDIUM", "other": "MEDIUM", "web": "LOW"}
DANGEROUS = {"ip-spoofing", "one-sided-flood", "port-scan", "brute-force-attempt",
             "external-db-access"}

PROBATION_MIN_TRUST = 0.2   # cold devices below this are confidently malicious
QUARANTINE_TRUST = 0.25     # device trust below this -> all its traffic dropped
COLD_OBSERVATIONS = 3       # fewer scored flow-observations than this = cold start
FLOW_WEIGHT = 0.25          # share of a decision that comes from the single flow vs device history


def device_id(ip, mac):
    return f"{ip}@{mac}"


def service_of(port):
    for name, ports in SERVICES.items():
        if port in ports:
            return name
    return "other"


# ── Layer 1: flow features ──────────────────────────────────────────────────────────
def flow_features(f):
    """f: dict with fwd_pkts, fwd_bytes, bwd_pkts, bwd_bytes, duration, pps, bps, proto,
    dport, src_ip, dst_ip (counters read from the switch)."""
    fwd = max(f["fwd_pkts"], 1)
    x = {
        "fwd_pkts": f["fwd_pkts"], "fwd_bytes": f["fwd_bytes"],
        "bwd_pkts": f["bwd_pkts"], "bwd_bytes": f["bwd_bytes"],
        "duration": f["duration"], "pps": f["pps"], "bps": f["bps"],
        "mean_fwd_pkt": f["fwd_bytes"] / fwd,
        "bwd_ratio": f["bwd_pkts"] / fwd,
        "zero_bwd": float(f["bwd_pkts"] == 0),
        "proto_tcp": float(f["proto"] == 6), "proto_udp": float(f["proto"] == 17),
        "proto_icmp": float(f["proto"] == 1),
        "src_internal": float(f["src_ip"].startswith(INTERNAL_PREFIX)),
        "dst_internal": float(f["dst_ip"].startswith(INTERNAL_PREFIX)),
    }
    svc = service_of(f["dport"])
    for name in list(SERVICES) + ["other"]:
        x[f"svc_{name}"] = float(svc == name)
    return x


# ── Layer 2: Knowledge-Graph context ────────────────────────────────────────────────
def graph_context(flows, now):
    """Neighbourhood features for every forward flow, from all recent flows in the graph.

    src_newflows  flows this device opened in the last WINDOW s   (floods, brute force)
    src_dports    distinct destination ports it touched           (port scans)
    src_dsts      distinct destinations it touched                (sweeps)
    src_pps       its total packet rate
    svc_flows     flows it opened to this same dst:port           (brute force, SYN flood)
    mac_ips       distinct source IPs seen behind its MAC         (IP spoofing)
    dst_srcs      distinct sources talking to this destination    (DDoS fan-in)
    dst_pps       total packet rate into this destination
    """
    recent = [f for f in flows if now - f["first_seen"] <= WINDOW]
    active = [f for f in flows if now - f["last_seen"] <= WINDOW]
    newflows, dports, dsts, svc = defaultdict(int), defaultdict(set), defaultdict(set), defaultdict(int)
    for f in recent:
        newflows[f["device"]] += 1
        dports[f["device"]].add(f["dport"])
        dsts[f["device"]].add(f["dst_ip"])
        svc[(f["device"], f["dst_ip"], f["dport"])] += 1
    src_pps, dst_srcs, dst_pps, mac_ips = defaultdict(float), defaultdict(set), defaultdict(float), defaultdict(set)
    for f in active:
        src_pps[f["device"]] += f["pps"]
        dst_srcs[f["dst_ip"]].add(f["src_ip"])
        dst_pps[f["dst_ip"]] += f["pps"]
    for f in flows:
        if now - f["first_seen"] <= MAC_WINDOW:
            mac_ips[f["src_mac"]].add(f["src_ip"])
    ctx = {}
    for f in flows:
        d = f["device"]
        ctx[f["key"]] = {
            "src_newflows": newflows[d], "src_dports": len(dports[d]), "src_dsts": len(dsts[d]),
            "src_pps": src_pps[d], "svc_flows": svc[(d, f["dst_ip"], f["dport"])],
            "mac_ips": len(mac_ips[f["src_mac"]]), "dst_srcs": len(dst_srcs[f["dst_ip"]]),
            "dst_pps": dst_pps[f["dst_ip"]],
        }
    return ctx


def model_input(x):
    """Log-scale the heavy-tailed counts so the network sees comparable magnitudes."""
    return {k: (math.log1p(v) if v >= 0 else -math.log1p(-v)) for k, v in x.items()}


# ── Layer 3: trust ──────────────────────────────────────────────────────────────────
class TrustModel:
    """Learned trust from train_live_model.py; label-free penalty rules until one exists."""

    def __init__(self, path=Path(__file__).parent / "models" / "live_trust_model.joblib"):
        self.model, self.columns = None, None
        if Path(path).exists():
            import joblib
            saved = joblib.load(path)
            self.model, self.columns = saved["model"], saved["columns"]

    @property
    def learned(self):
        return self.model is not None

    def trust(self, xs):
        if not xs:
            return []
        if self.model is None:
            return [self._rules(x) for x in xs]
        import pandas as pd
        X = pd.DataFrame([model_input(x) for x in xs]).reindex(columns=self.columns, fill_value=0.0)
        return list(1.0 - self.model.predict_proba(X)[:, 1])

    @staticmethod
    def _rules(x):
        s = 0.9
        s -= 0.15 * (x["pps"] > 200) + 0.10 * (x["zero_bwd"] and x["fwd_pkts"] > 0)
        s -= 0.15 * (x["svc_flows"] > 10) + 0.15 * (x["src_dports"] > 20)
        s -= 0.20 * (x["mac_ips"] > 5) + 0.05 * (x["dst_srcs"] > 20)
        return max(0.0, min(1.0, s))


class DeviceTrust:
    """Per-device trust: time-decayed average of its flow trust, pulled towards a neutral
    prior until there is evidence. A device never seen before (or a new holder of a reused IP)
    sits at the prior, 0.5."""

    def __init__(self, half_life=60.0, prior=0.5, prior_weight=3.0):
        self.half_life, self.prior, self.prior_weight = half_life, prior, prior_weight
        self.state = {}   # device -> [sum_w, sum_wt, last_t, n_obs, first_seen]

    def _decay(self, s, now):
        k = 0.5 ** ((now - s[2]) / self.half_life)
        s[0] *= k
        s[1] *= k
        s[2] = now

    def observe(self, dev, trust, now, weight=1.0):
        s = self.state.setdefault(dev, [0.0, 0.0, now, 0, now])
        self._decay(s, now)
        s[0] += weight
        s[1] += weight * trust
        s[3] += 1

    def value(self, dev, now):
        s = self.state.get(dev)
        if s is None:
            return self.prior
        self._decay(s, now)
        return (self.prior_weight * self.prior + s[1]) / (self.prior_weight + s[0])

    def cold(self, dev, now=None):
        """Cold = too little RECENT evidence: a new device, or one whose history has faded
        (e.g. it was away, or the controller was paused). Counting all past observations would
        treat a device at the neutral prior after a long gap as known, and drop it from
        HIGH-sensitivity services instead of putting it on probation."""
        s = self.state.get(dev)
        if s is None:
            return True
        if now is not None:
            self._decay(s, now)
        return s[0] < COLD_OBSERVATIONS


def effective_trust(flow_trust, device_trust):
    """What a decision is based on: this flow's evidence combined with the device's track
    record (which already includes this flow). One odd-looking connection from a device with a
    long clean history is not dropped; a device whose flows keep looking bad falls fast."""
    return FLOW_WEIGHT * flow_trust + (1 - FLOW_WEIGHT) * device_trust


def risk_level(trust):
    return "LOW" if trust >= 0.7 else "MEDIUM" if trust >= 0.4 else "HIGH"


# ── Layer 4: semantics ──────────────────────────────────────────────────────────────
def semantic_tags(f, x):
    svc = service_of(f["dport"])
    external = not f["src_ip"].startswith(INTERNAL_PREFIX)
    if x["mac_ips"] > 5:
        behaviour = "ip-spoofing"
    elif x["zero_bwd"] and (x["svc_flows"] > 50 or x["pps"] > 200):
        behaviour = "one-sided-flood"
    elif x["src_dports"] > 20:
        behaviour = "port-scan"
    elif svc == "remote" and x["svc_flows"] > 10:
        behaviour = "brute-force-attempt"
    elif svc == "db" and external:
        behaviour = "external-db-access"
    elif f["dport"] == 23:
        behaviour = "legacy-protocol-risk"
    elif x["fwd_bytes"] > 5e6 and x["duration"] < 2:
        behaviour = "data-burst"
    else:
        behaviour = "normal-behaviour"
    return {"service": svc, "sensitivity": SENSITIVITY[svc], "behaviour": behaviour,
            "origin": "external" if external else "internal"}


# ── Layer 5: policy ─────────────────────────────────────────────────────────────────
def decide(trust, tags, cold, use_behaviour=True, intents=()):
    """Returns (path_type, policy number, reason). Order: dangerous behaviour, operator intent
    (deny / isolate / only-may-reach), trust x sensitivity (+ probation), then intent refinements
    (requires trust >= X, inspect). intents: (action, min_trust, text) from IntentGraph.match().
    use_behaviour=False switches off the hand-written behaviour overrides (ablation)."""
    sens, beh = tags["sensitivity"], tags["behaviour"]
    if use_behaviour and beh in DANGEROUS:
        return "BLOCKED", 7, f"dangerous behaviour: {beh}"
    denied = [text for action, _, text in intents if action == "deny"]
    if denied:
        return "BLOCKED", 10, f"intent: {denied[0]}"
    path, policy, reason = _trust_policy(trust, tags, cold, use_behaviour)
    required = [(m, text) for action, m, text in intents if action == "min_trust"]
    if required:
        need, text = max(required)
        if trust < need and policy != 9:
            return "BLOCKED", 11, f"intent: {text} (trust {trust:.2f})"
    inspect = [text for action, _, text in intents if action == "inspect"]
    if inspect and path == "DIRECT":
        return "REROUTED", 12, f"intent: {inspect[0]}"
    return path, policy, reason


def _trust_policy(trust, tags, cold, use_behaviour):
    sens, beh = tags["sensitivity"], tags["behaviour"]
    if use_behaviour and beh == "legacy-protocol-risk":
        return "REROUTED", 8, "legacy protocol (Telnet) inspected"
    would_block = (trust >= 0.4 and sens == "HIGH") or (trust < 0.4 and sens != "LOW")
    if cold and would_block and PROBATION_MIN_TRUST <= trust < 0.7:
        return "REROUTED", 9, "cold-start probation: new device inspected, not dropped"
    if trust >= 0.7:
        return "DIRECT", 1, f"trust {trust:.2f} high"
    if trust >= 0.4:
        if sens == "LOW":
            return "DIRECT", 2, f"trust {trust:.2f} enough for LOW-sensitivity {tags['service']}"
        if sens == "MEDIUM":
            return "REROUTED", 3, f"trust {trust:.2f} medium: inspect {tags['service']}"
        return "BLOCKED", 4, f"trust {trust:.2f} insufficient for HIGH-sensitivity {tags['service']}"
    if sens == "LOW":
        return "REROUTED", 5, f"trust {trust:.2f} low: inspect even LOW-sensitivity traffic"
    return "BLOCKED", 6, f"trust {trust:.2f} rejected for {sens}-sensitivity {tags['service']}"
