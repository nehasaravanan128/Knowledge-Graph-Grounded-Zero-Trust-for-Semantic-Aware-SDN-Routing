"""KG-grounded Zero Trust SDN controller (os-ken / Ryu, OpenFlow 1.3).

The core switch s1 is the policy enforcement point. Every new IPv4 connection (5-tuple) is sent
to the controller, which installs one OpenFlow rule per flow. Every POLL seconds it reads those
rules' packet/byte counters back from the switch and runs the layers:

  L1 counters -> flow features     L2 Knowledge Graph (devices = IP@MAC, flows = edges)
  L3 learned trust per flow + time-decayed device trust (neutral prior for new devices)
  L4 service / sensitivity / behaviour tags     L5 ordered policy table (+ Policy 9 probation)
  L6 OpenFlow: FORWARD (NORMAL), REDIRECT (mirror to ids + forward), DROP, device quarantine
     plus an audit log line for every change. Decisions feed back into device trust.

Modes (env KGZT_MODE): "enforce" (default) or "collect" (allow everything, log features for
training). Ablation configurations (env KGZT_CONFIG):
  full        learned trust (flow + graph features) + hand-written behaviour rules   [default]
  no_rules    learned trust (flow + graph features) only
  no_graph    learned trust from flow features only, no behaviour rules
  rules_only  label-free penalty rules for trust + behaviour rules (nothing learned)
  off         no enforcement at all (baseline)
  gnn         GraphSAGE GNN trust (gnn.py) + behaviour rules
  gnn_no_rules  GraphSAGE GNN trust only
Started by run_controller.py.
"""
import csv
import ipaddress
import json
import os
import time
from collections import deque
from pathlib import Path

import networkx as nx
from os_ken.base import app_manager
from os_ken.controller import ofp_event
from os_ken.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from os_ken.lib import hub
from os_ken.lib.packet import ethernet, ipv4, packet, tcp, udp
from os_ken.ofproto import ofproto_v1_3

from kgzt_core import (QUARANTINE_TRUST, DeviceTrust, TrustModel, decide, device_id,
                       WINDOW, effective_trust, flow_features, graph_context, risk_level,
                       model_input, semantic_tags, service_of)
from intents import load as load_intents
from network_plan import CORE_DPID, HOSTS, INSPECTION_PORT_NAME, INTERNAL_PREFIX

HERE = Path(__file__).parent
OUT = HERE / "output"
WWW = HERE / "www"
POLL = 2.0
FLOW_COOKIE = 0x6B67        # marks per-flow rules installed by this app
FLOW_PRIORITY, QUARANTINE_PRIORITY, SPOOF_PRIORITY, INTENT_PRIORITY = 10, 90, 95, 80
FLOW_IDLE = 10              # per-flow rules expire after 10 s without packets
QUARANTINE_SECS = 300       # device quarantine, then it is re-evaluated
# GNN panic guard: if most long-trusted devices are suddenly distrusted in the same poll, the model
# (not the network) has gone wrong - decide those devices from their history for that poll
TRUSTED_LEVEL, TRUSTED_MIN_OBS = 0.8, 10
PANIC_FRACTION, PANIC_MIN_DEVICES = 0.5, 3
PANIC_MAX_POLLS = 6         # a "panic" lasting longer than this (12 s) is believed: it may be a real,
                            # coordinated compromise, and the guard must not hide it forever
NAME_BY_MAC = {mac: name for name, (ip, mac, sw, role) in HOSTS.items()}
ROLE_BY_MAC = {mac: role for name, (ip, mac, sw, role) in HOSTS.items()}


class KGZTController(app_manager.OSKenApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = os.environ.get("KGZT_MODE", "enforce")
        self.config = os.environ.get("KGZT_CONFIG", "full")
        self.enforce = self.mode == "enforce" and self.config != "off"
        self.use_behaviour = self.config in ("full", "rules_only", "gnn")
        self.gnn, self.gnn_hist, self.panic_streak = None, deque(), 0
        # Semantic Intent Layer: operator intent compiled into graph constraints (intents.py)
        self.intents = load_intents(os.environ.get("KGZT_INTENTS", HERE / "intents.txt"))
        self.logger.info("intents: %s", self.intents.summary())
        if self.config.startswith("gnn"):
            from gnn import GNNTrust     # torch is only needed for the GNN configurations
            self.gnn = GNNTrust.load(HERE / "models" / "live_trust_gnn.pt")
        self.core = None
        self.ids_port = None
        self.flows = {}             # 5-tuple key -> flow record (both directions)
        self.graph = nx.DiGraph()   # the live Network Knowledge Graph
        models = HERE / "models"
        self.model = TrustModel({"no_graph": models / "live_trust_model_flow.joblib",
                                 "rules_only": models / "none"}.get(self.config,
                                                                    models / "live_trust_model.joblib"))
        self.devtrust = DeviceTrust()
        self.dev_ctx = {}           # device -> latest graph context (used at first packet)
        self.quarantine = {}        # device or mac -> (until, reason)
        self.timeline = {}          # device -> deque of (t, trust)
        self.audit = deque(maxlen=40)
        self.counts = {"flows_seen": 0, "DIRECT": 0, "REROUTED": 0, "BLOCKED": 0, "quarantines": 0,
                       "gnn_panics": 0}
        self.stats_buf = []
        self.t0 = time.time()
        OUT.mkdir(exist_ok=True)
        WWW.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.audit_f = open(OUT / f"audit_log_{self.mode}_{self.config}_{stamp}.csv", "w", newline="")
        self.audit_w = csv.writer(self.audit_f)
        self.audit_w.writerow(["time", "device", "host", "dst", "service", "sensitivity",
                               "behaviour", "flow_trust", "device_trust", "cold_start",
                               "policy", "path", "openflow_action", "reason"])
        self.collect_w = None
        if self.mode == "collect":
            self.collect_f = open(OUT / f"collected_flows_{stamp}.csv", "w", newline="")
        self.logger.info("KGZT controller: mode=%s config=%s, trust model=%s", self.mode, self.config,
                         "GNN" if self.gnn else "learned MLP" if self.model.learned else "rules")
        hub.spawn(self._poll_loop)

    # ── switch setup ────────────────────────────────────────────────────────────────
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features(self, ev):
        dp = ev.msg.datapath
        ofp, p = dp.ofproto, dp.ofproto_parser
        normal = [p.OFPActionOutput(ofp.OFPP_NORMAL)]
        self._add_flow(dp, 0, p.OFPMatch(), normal)            # everything else: plain switching
        if dp.id != CORE_DPID and self.enforce:
            self._install_intent_rules(dp)
        if dp.id == CORE_DPID:
            self.core = dp
            to_ctrl = [p.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)]
            self._add_flow(dp, 1, p.OFPMatch(eth_type=0x0800), to_ctrl)  # new IPv4 flow -> us
            dp.send_msg(p.OFPPortDescStatsRequest(dp, 0))
        self.logger.info("switch s%d connected", dp.id)

    def _install_intent_rules(self, dp):
        """deny / isolate intents compiled proactively into drop rules on switches the core never
        sees traffic from (e.g. finance floor <-> engineering floor through the distribution switch)."""
        p = dp.ofproto_parser
        rules = self.intents.static_denies()
        for src, dst, ports, text in rules:
            m = {"eth_type": 0x0800}
            for key, addr in (("ipv4_src", src), ("ipv4_dst", dst)):
                if addr and addr.startswith("mac:"):        # a named machine, wherever its IP is
                    m["eth_src" if key == "ipv4_src" else "eth_dst"] = addr[4:]
                elif addr:
                    net = ipaddress.ip_network(addr, strict=False)
                    m[key] = (str(net.network_address), str(net.netmask)) if net.prefixlen < 32 else str(net.network_address)
            for port in ports or [None]:
                for proto, field in ((6, "tcp_dst"), (17, "udp_dst")) if port else [(None, None)]:
                    mm = dict(m, ip_proto=proto, **{field: port}) if port else m
                    self._add_flow(dp, INTENT_PRIORITY, p.OFPMatch(**mm), [])
        if rules:
            self.logger.info("s%d: %d intent drop rules installed", dp.id, len(rules))

    @set_ev_cls(ofp_event.EventOFPPortDescStatsReply, MAIN_DISPATCHER)
    def port_desc(self, ev):
        for port in ev.msg.body:
            if port.name.decode() == INSPECTION_PORT_NAME:
                self.ids_port = port.port_no
                self.logger.info("inspection host on s1 port %d", port.port_no)

    def _add_flow(self, dp, priority, match, actions, idle=0, hard=0, cookie=0,
                  command=None):
        ofp, p = dp.ofproto, dp.ofproto_parser
        inst = [p.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)] if actions else []
        dp.send_msg(p.OFPFlowMod(dp, cookie=cookie, command=ofp.OFPFC_ADD if command is None else command,
                                 idle_timeout=idle, hard_timeout=hard, priority=priority,
                                 match=match, instructions=inst))

    def _actions(self, path):
        ofp, p = self.core.ofproto, self.core.ofproto_parser
        if path == "BLOCKED":
            return []
        if path == "REROUTED" and self.ids_port is not None:
            return [p.OFPActionOutput(self.ids_port), p.OFPActionOutput(ofp.OFPP_NORMAL)]
        return [p.OFPActionOutput(ofp.OFPP_NORMAL)]

    def _match(self, key):
        src, dst, proto, sport, dport = key
        p = self.core.ofproto_parser
        m = {"eth_type": 0x0800, "ipv4_src": src, "ipv4_dst": dst, "ip_proto": proto}
        if proto == 6:
            m.update(tcp_src=sport, tcp_dst=dport)
        elif proto == 17:
            m.update(udp_src=sport, udp_dst=dport)
        return p.OFPMatch(**m)

    # ── first packet of every new flow ──────────────────────────────────────────────
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in(self, ev):
        msg = ev.msg
        dp = msg.datapath
        if dp.id != CORE_DPID:
            return
        pkt = packet.Packet(msg.data)
        eth, ip = pkt.get_protocol(ethernet.ethernet), pkt.get_protocol(ipv4.ipv4)
        if ip is None:
            return
        l4 = pkt.get_protocol(tcp.tcp) or pkt.get_protocol(udp.udp)
        sport, dport = (l4.src_port, l4.dst_port) if l4 else (0, 0)
        key = (ip.src, ip.dst, ip.proto, sport, dport)
        now = time.time()

        if key not in self.flows:
            reverse = (ip.dst, ip.src, ip.proto, dport, sport)
            fwd = self.flows.get(reverse)
            rec = {"key": key, "src_ip": ip.src, "dst_ip": ip.dst, "src_mac": eth.src,
                   "dst_mac": eth.dst, "proto": ip.proto, "sport": sport, "dport": dport,
                   "device": device_id(ip.src, eth.src), "dst_device": device_id(ip.dst, eth.dst),
                   "first_seen": now, "last_seen": now, "pkts": 0, "bytes": 0, "duration": 0.0,
                   "prev": None, "pps": 0.0, "bps": 0.0,
                   "direction": "bwd" if fwd and fwd["direction"] == "fwd" else "fwd",
                   "reverse": reverse, "path": "DIRECT", "policy": 0}
            self.flows[key] = rec
            if rec["direction"] == "fwd":
                self.counts["flows_seen"] += 1
                path, policy, reason = self._first_packet_decision(rec, now)
            else:   # replies follow the decision made for the connection they belong to
                path, policy, reason = fwd["path"], fwd["policy"], "reply direction"
            rec["path"], rec["policy"] = path, policy
            self._add_flow(dp, FLOW_PRIORITY, self._match(key), self._actions(path),
                           idle=FLOW_IDLE, cookie=FLOW_COOKIE)
            if rec["direction"] == "fwd" and path != "DIRECT":
                self._audit(rec, None, self.devtrust.value(rec["device"], now), path, policy, reason, now)
        else:
            path = self.flows[key]["path"]
        actions = self._actions(path)
        if actions:
            p = dp.ofproto_parser
            dp.send_msg(p.OFPPacketOut(dp, buffer_id=dp.ofproto.OFP_NO_BUFFER,
                                       in_port=msg.match["in_port"], actions=actions, data=msg.data))

    def _first_packet_decision(self, rec, now):
        """No counters yet: decide from the device's trust and what the graph knows about it."""
        if not self.enforce:
            return "DIRECT", 0, "not enforcing"
        dev = rec["device"]
        trust = self.devtrust.value(dev, now)
        x = flow_features({"fwd_pkts": 1, "fwd_bytes": 0, "bwd_pkts": 0, "bwd_bytes": 0,
                           "duration": 0.0, "pps": 0.0, "bps": 0.0, "proto": rec["proto"],
                           "dport": rec["dport"], "src_ip": rec["src_ip"], "dst_ip": rec["dst_ip"]})
        x.update(self.dev_ctx.get(dev, {"src_newflows": 0, "src_dports": 0, "src_dsts": 0,
                                        "src_pps": 0.0, "svc_flows": 0, "mac_ips": 0,
                                        "dst_srcs": 0, "dst_pps": 0.0}))
        x["zero_bwd"] = 0.0     # nothing can be said about replies yet
        # the cached context counts the device's flows to *some* service; this new flow needs
        # the count for its own dst:port (brute-force check), e.g. not pc1's web traffic
        if service_of(rec["dport"]) == "remote":
            x["svc_flows"] = sum(1 for f in self.flows.values()
                                 if f["direction"] == "fwd" and f["device"] == dev
                                 and f["dst_ip"] == rec["dst_ip"] and f["dport"] == rec["dport"]
                                 and now - f["first_seen"] <= WINDOW)
        tags = semantic_tags(rec, x)
        rec["tags"] = tags
        return decide(trust, tags, self.devtrust.cold(dev, now), self.use_behaviour,
                      self.intents.match(rec["src_ip"], rec["dst_ip"], rec["dport"],
                                         rec["src_mac"], rec["dst_mac"]))

    # ── periodic evaluation from switch counters ───────────────────────────────────
    def _poll_loop(self):
        while True:
            hub.sleep(POLL)
            if self.core is not None:
                p = self.core.ofproto_parser
                self.stats_buf = []
                self.core.send_msg(p.OFPFlowStatsRequest(self.core, cookie=FLOW_COOKIE,
                                                         cookie_mask=0xFFFFFFFFFFFFFFFF))
            self._expire_quarantines(time.time())

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def flow_stats(self, ev):
        self.stats_buf.extend(ev.msg.body)
        if ev.msg.flags & ev.msg.datapath.ofproto.OFPMPF_REPLY_MORE:
            return
        now = time.time()
        present = set()
        for st in self.stats_buf:
            m = st.match
            proto = m.get("ip_proto")
            sport = m.get("tcp_src", m.get("udp_src", 0))
            dport = m.get("tcp_dst", m.get("udp_dst", 0))
            key = (m.get("ipv4_src"), m.get("ipv4_dst"), proto, sport, dport)
            rec = self.flows.get(key)
            if rec is None:
                continue
            present.add(key)
            if st.packet_count > rec["pkts"]:
                rec["last_seen"] = now
            rec["prev"] = (rec["pkts"], rec["bytes"], rec.get("polled", rec["first_seen"]))
            rec["pkts"], rec["bytes"] = st.packet_count, st.byte_count
            rec["duration"] = st.duration_sec + st.duration_nsec * 1e-9
            dt = max(now - rec["prev"][2], 1.0)      # a flow seconds old has no meaningful "rate" yet
            rec["pps"] = (rec["pkts"] - rec["prev"][0]) / dt
            rec["bps"] = (rec["bytes"] - rec["prev"][1]) / dt
            rec["polled"] = now
        # forget flows whose rule has expired
        for key in [k for k, r in self.flows.items() if k not in present and now - r["last_seen"] > 15]:
            del self.flows[key]
        self._evaluate(now)

    def _evaluate(self, now):
        fwd = [r for r in self.flows.values() if r["direction"] == "fwd"]
        ctx = graph_context(fwd, now)
        scored, xs = [], []
        for r in fwd:
            if r.get("polled") is None or (r["prev"] and r["pkts"] == r["prev"][0] and r.get("scored")):
                continue            # nothing new since it was last scored
            if r["path"] == "BLOCKED":
                continue            # its counters now show our drop, not the device's behaviour
            back = self.flows.get(r["reverse"], {})
            x = flow_features({"fwd_pkts": r["pkts"], "fwd_bytes": r["bytes"],
                               "bwd_pkts": back.get("pkts", 0), "bwd_bytes": back.get("bytes", 0),
                               "duration": r["duration"], "pps": r["pps"], "bps": r["bps"],
                               "proto": r["proto"], "dport": r["dport"], "src_ip": r["src_ip"],
                               "dst_ip": r["dst_ip"]})
            x.update(ctx[r["key"]])
            self.dev_ctx[r["device"]] = ctx[r["key"]]
            scored.append(r)
            xs.append(x)
        trusts = self._gnn_trust(scored, xs, now) if self.gnn else self.model.trust(xs)
        if self.gnn:
            trusts = self._panic_guard(scored, trusts, now)

        if self.mode == "collect":
            self._log_training_rows(scored, xs, now)
        for r, x, t in zip(scored, xs, trusts):
            dev = r["device"]
            cold = self.devtrust.cold(dev, now)
            self.devtrust.observe(dev, t, now)
            r["scored"], r["trust"] = True, t
            tags = semantic_tags(r, x)
            r["tags"] = tags
            if not self.enforce:
                continue
            dev_t = self.devtrust.value(dev, now)
            path, policy, reason = decide(effective_trust(t, dev_t), tags, cold, self.use_behaviour,
                                          self.intents.match(r["src_ip"], r["dst_ip"], r["dport"],
                                                             r["src_mac"], r["dst_mac"]))
            if (path, policy) != (r["path"], r["policy"]):
                self._apply(r, path, policy)
                self._audit(r, t, dev_t, path, policy, reason, now)
            if self.use_behaviour and tags["behaviour"] == "ip-spoofing":
                self._quarantine_mac(r["src_mac"], now, "one NIC sending from many IPs (spoofing)")

        if self.enforce:
            for dev in {r["device"] for r in scored}:
                dt = self.devtrust.value(dev, now)
                if dt < QUARANTINE_TRUST and not self.devtrust.cold(dev, now):
                    self._quarantine_device(dev, now, f"device trust {dt:.2f} < {QUARANTINE_TRUST}")
        self._update_graph(now)
        self._write_state(now)

    def _gnn_trust(self, scored, xs, now):
        """GNN over the last WINDOW seconds of the Knowledge Graph (built exactly as in training:
        one edge per scored flow-observation, MAC nodes linked to the IPs they used)."""
        if not scored:
            return []
        from gnn import build_graph
        cols = self.gnn.columns
        for r, x in zip(scored, xs):
            mx = model_input(x)
            self.gnn_hist.append((now, r["src_ip"], r["dst_ip"], r["src_mac"], [mx[c] for c in cols]))
        while self.gnn_hist and self.gnn_hist[0][0] <= now - WINDOW:
            self.gnn_hist.popleft()
        rows = list(self.gnn_hist)
        g = build_graph([h[1] for h in rows], [h[2] for h in rows], [h[4] for h in rows],
                        lambda n: str(n).startswith(INTERNAL_PREFIX), src_macs=[h[3] for h in rows])
        p = self.gnn.predict(g)
        if os.environ.get("KGZT_DEBUG"):     # what the GNN saw when it distrusted a known-good host
            names = {mac: n for n, (ip, mac, sw, role) in HOSTS.items() if role != "attacker"}
            sus = [(r["src_ip"], r["dst_ip"], r["dport"], round(float(v), 3), x)
                   for r, x, v in zip(scored, xs, p[-len(scored):]) if v > 0.5 and r["src_mac"] in names]
            with open(OUT / "gnn_debug.jsonl", "a") as f:
                f.write(json.dumps({"t": round(now - self.t0, 1), "rows": len(rows), "scored": len(scored),
                                    "nodes": int(g.num_nodes), "mean_p": round(float(p.mean()), 3),
                                    "x_mean": [round(float(v), 2) for v in g.x.mean(0)],
                                    "suspicious_benign": sus[:5], "n_sus": len(sus)}) + "\n")
        return [1.0 - float(v) for v in p[-len(scored):]]      # this poll's flows are the newest rows

    def _panic_guard(self, scored, trusts, now):
        """A real attack is a few devices misbehaving. If at least half of the long-trusted devices
        active in this poll (and at least PANIC_MIN_DEVICES of them) are suddenly scored as attackers
        at once, treat the GNN output as a model failure: for those devices use their own history
        (device trust) instead, so the bad scores neither block them nor drag their trust down.
        Untrusted and new devices keep their GNN score, and behaviour rules still apply."""
        trusted = {}
        for r, t in zip(scored, trusts):
            dev = r["device"]
            s = self.devtrust.state.get(dev)
            if s and s[3] >= TRUSTED_MIN_OBS and self.devtrust.value(dev, now) >= TRUSTED_LEVEL:
                trusted[dev] = trusted.get(dev, False) or t < 0.5
        flagged = sum(trusted.values())
        if len(trusted) < PANIC_MIN_DEVICES or flagged < PANIC_MIN_DEVICES or flagged < PANIC_FRACTION * len(trusted):
            self.panic_streak = 0
            return trusts
        self.panic_streak += 1
        if self.panic_streak > PANIC_MAX_POLLS:
            if self.panic_streak == PANIC_MAX_POLLS + 1:
                self._audit_line(now, "*@*", "GNN-PANIC", "guard released",
                                 f"distrust persisted over {PANIC_MAX_POLLS} polls - treated as real")
            return trusts
        self.counts["gnn_panics"] += 1
        self._audit_line(now, "*@*", "GNN-PANIC",
                         f"fell back to device history for {len(trusted)} long-trusted devices",
                         f"GNN distrusted {flagged} of {len(trusted)} long-trusted devices in one poll")
        return [self.devtrust.value(r["device"], now) if r["device"] in trusted else t
                for r, t in zip(scored, trusts)]

    # ── Layer 6: enforcement ────────────────────────────────────────────────────────
    def _apply(self, r, path, policy):
        r["path"], r["policy"] = path, policy
        ofp = self.core.ofproto
        for key in (r["key"], r["reverse"]):          # both directions of the connection
            if key in self.flows:
                self.flows[key]["path"] = path
                self._add_flow(self.core, FLOW_PRIORITY, self._match(key), self._actions(path),
                               idle=FLOW_IDLE, cookie=FLOW_COOKIE, command=ofp.OFPFC_MODIFY_STRICT)
        self.counts[path] += 1

    def _quarantine_device(self, dev, now, reason):
        if dev in self.quarantine:
            return
        ip, mac = dev.split("@")
        p = self.core.ofproto_parser
        # matches IP *and* MAC: a different machine later given this IP is not affected
        self._add_flow(self.core, QUARANTINE_PRIORITY,
                       p.OFPMatch(eth_type=0x0800, eth_src=mac, ipv4_src=ip), [], hard=QUARANTINE_SECS)
        self.quarantine[dev] = (now + QUARANTINE_SECS, reason)
        self.counts["quarantines"] += 1
        self._audit_line(now, dev, "QUARANTINE", f"drop eth_src={mac} ipv4_src={ip} for {QUARANTINE_SECS}s", reason)

    def _quarantine_mac(self, mac, now, reason):
        if mac in self.quarantine:
            return
        p = self.core.ofproto_parser
        self._add_flow(self.core, SPOOF_PRIORITY, p.OFPMatch(eth_src=mac), [], hard=QUARANTINE_SECS)
        self.quarantine[mac] = (now + QUARANTINE_SECS, reason)
        self.counts["quarantines"] += 1
        self._audit_line(now, f"*@{mac}", "QUARANTINE", f"drop eth_src={mac} for {QUARANTINE_SECS}s", reason)

    def _expire_quarantines(self, now):
        for k in [k for k, (until, _) in self.quarantine.items() if until <= now]:
            del self.quarantine[k]

    # ── audit, graph, dashboard state ───────────────────────────────────────────────
    def _audit(self, r, flow_trust, dev_trust, path, policy, reason, now):
        tags = r.get("tags", {})
        action = {"BLOCKED": "DROP", "REROUTED": "REDIRECT->INSPECTION+FORWARD",
                  "DIRECT": "FORWARD"}[path]
        row = [time.strftime("%H:%M:%S", time.localtime(now)), r["device"],
               NAME_BY_MAC.get(r["src_mac"], "?"), f"{r['dst_ip']}:{r['dport']}",
               tags.get("service", ""), tags.get("sensitivity", ""), tags.get("behaviour", ""),
               "" if flow_trust is None else round(flow_trust, 3), round(dev_trust, 3),
               self.devtrust.cold(r["device"], now), policy, path, action, reason]
        self.audit_w.writerow(row)
        self.audit_f.flush()
        self.audit.appendleft(dict(zip(["time", "device", "host", "dst", "service", "sensitivity",
                                        "behaviour", "flow_trust", "device_trust", "cold",
                                        "policy", "path", "action", "reason"], row)))

    def _audit_line(self, now, dev, path, action, reason):
        host = NAME_BY_MAC.get(dev.split("@")[1], "?")
        row = [time.strftime("%H:%M:%S", time.localtime(now)), dev, host, "*", "", "", "", "",
               "", "", "-", path, action, reason]
        self.audit_w.writerow(row)
        self.audit_f.flush()
        self.audit.appendleft({"time": row[0], "device": dev, "host": host, "dst": "*",
                               "path": path, "action": action, "reason": reason, "policy": "-"})
        self.logger.info("%s %s: %s", path, dev, reason)

    def _update_graph(self, now):
        g = self.graph
        g.clear()
        for r in self.flows.values():
            if r["direction"] != "fwd":
                continue
            for dev, ip, mac in ((r["device"], r["src_ip"], r["src_mac"]),
                                 (r["dst_device"], r["dst_ip"], r["dst_mac"])):
                if dev not in g:
                    g.add_node(dev, ip=ip, mac=mac, host=NAME_BY_MAC.get(mac, "?"),
                               role=ROLE_BY_MAC.get(mac, "unknown"))
            e = g.get_edge_data(r["device"], r["dst_device"])
            if e is None:
                g.add_edge(r["device"], r["dst_device"], flows=0, paths={}, services=set())
                e = g.get_edge_data(r["device"], r["dst_device"])
            e["flows"] += 1
            e["paths"][r["path"]] = e["paths"].get(r["path"], 0) + 1
            e["services"].add(r.get("tags", {}).get("service", "?"))
        for dev in g.nodes:
            t = self.devtrust.value(dev, now)
            q = dev in self.quarantine or g.nodes[dev]["mac"] in self.quarantine
            g.nodes[dev].update(trust=round(t, 3), risk=risk_level(t), cold=self.devtrust.cold(dev, now),
                                quarantined=q)
            if dev in self.devtrust.state:
                self.timeline.setdefault(dev, deque(maxlen=120)).append((round(now - self.t0, 1), round(t, 3)))

    def _write_state(self, now):
        g = self.graph
        state = {
            "mode": self.mode, "config": self.config,
            "model": "GNN (GraphSAGE)" if self.gnn else "learned MLP" if self.model.learned else "rules",
            "uptime": round(now - self.t0), "counts": self.counts,
            "devices": [{"id": d, **{k: (sorted(v) if isinstance(v, set) else v) for k, v in a.items()}}
                        for d, a in g.nodes(data=True)],
            "edges": [{"src": u, "dst": v, "flows": a["flows"], "paths": a["paths"],
                       "services": sorted(a["services"])} for u, v, a in g.edges(data=True)],
            "intents": self.intents.lines,
            "quarantine": [{"who": k, "seconds_left": round(until - now), "reason": why}
                           for k, (until, why) in self.quarantine.items()],
            "audit": list(self.audit),
            "timeline": {d: list(v) for d, v in self.timeline.items() if d in g},
        }
        tmp = WWW / "state.json.tmp"
        tmp.write_text(json.dumps(state))
        os.replace(tmp, WWW / "state.json")

    def _log_training_rows(self, scored, xs, now):
        if not scored:
            return
        if self.collect_w is None:
            cols = ["time", "src_ip", "src_mac", "dst_ip", "dport", "proto"] + list(xs[0])
            self.collect_w = csv.DictWriter(self.collect_f, fieldnames=cols)
            self.collect_w.writeheader()
        for r, x in zip(scored, xs):
            self.collect_w.writerow({"time": round(now, 2), "src_ip": r["src_ip"], "src_mac": r["src_mac"],
                                     "dst_ip": r["dst_ip"], "dport": r["dport"], "proto": r["proto"], **x})
        self.collect_f.flush()
