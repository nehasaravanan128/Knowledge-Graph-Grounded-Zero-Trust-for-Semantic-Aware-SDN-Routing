"""Semantic Intent Layer: operator intent -> graph-native constraints.

The operator writes policy as intent in intents.txt:

    group finance   = pc7, pc8, 192.168.20.23, 192.168.20.24-25
    group guests    = 203.0.113.0/24
    service ssh     = 22
    isolate guests from databases            # no traffic either way
    deny printers -> finance                 # no traffic this direction
    only admins may reach shell:ssh          # everyone else is blocked from shell's ssh
    inspect partners -> *                    # mirror to the inspection node
    databases requires trust >= 0.8          # raise the bar for this destination

compile() turns each line into Knowledge-Graph structure: every group is a Group node, every
device a Device node with a MEMBER_OF edge to its groups, and every intent a POLICY edge
between group nodes carrying {action, service, min_trust, text}. match() answers "which intents
govern this flow?" by graph traversal - device -> its groups -> POLICY edges -> destination's
groups - so the result is traceable to the exact intent line that produced it.

Identity: a member named by host name ("pc7") is the *machine*, so its Device node is keyed by MAC
("mac:02:00:..."). It keeps its groups when DHCP moves it to another address, and a different
machine that is later handed its old address does not inherit them. Members written as an address,
range or CIDR are address based on purpose. Without a MAC (offline tests), a host name falls back
to the address the network plan gives it.
"""
import ipaddress
import re

import networkx as nx

from kgzt_core import SERVICES
from network_plan import HOSTS

ANY = "*"


class IntentError(ValueError):
    pass


class IntentGraph:
    def __init__(self, text=""):
        self.g = nx.MultiDiGraph()
        self.g.add_node(ANY, kind="Group", members=["everything"])
        self.services = {name: set(ports) for name, ports in SERVICES.items()}
        self.ranges = {}            # group -> list of ip_network (CIDRs and ranges)
        self.planned_mac = {}       # planned IP of a named host -> its MAC (fallback without a MAC)
        self.lines = []
        if text:
            self.compile(text)

    # ── compile ─────────────────────────────────────────────────────────────────────
    def compile(self, text):
        for no, raw in enumerate(text.splitlines(), 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            try:
                self._compile_line(line)
            except IntentError as e:
                raise IntentError(f"intents line {no}: {raw.strip()!r}: {e}") from None
            self.lines.append(line)
        return self

    def _compile_line(self, line):
        if m := re.fullmatch(r"group\s+([\w.-]+)\s*=\s*(.+)", line):
            self._group(m.group(1), [x.strip() for x in m.group(2).split(",")])
        elif m := re.fullmatch(r"service\s+([\w-]+)\s*=\s*([\d,\s]+)", line):
            self.services[m.group(1)] = {int(p) for p in m.group(2).split(",")}
        elif m := re.fullmatch(r"isolate\s+(\S+)\s+from\s+(\S+)", line):
            for a, b in ((m.group(1), m.group(2)), (m.group(2), m.group(1))):
                self._policy(a, b, "deny", line)
        elif m := re.fullmatch(r"deny\s+(\S+)\s*->\s*(\S+)", line):
            self._policy(m.group(1), m.group(2), "deny", line)
        elif m := re.fullmatch(r"inspect\s+(\S+)\s*->\s*(\S+)", line):
            self._policy(m.group(1), m.group(2), "inspect", line)
        elif m := re.fullmatch(r"only\s+(\S+)\s+may\s+reach\s+(\S+)", line):
            self._policy(m.group(1), m.group(2), "only", line)
        elif m := re.fullmatch(r"(\S+)\s+requires\s+trust\s*>=\s*([\d.]+)", line):
            self._policy(ANY, m.group(1), "min_trust", line, min_trust=float(m.group(2)))
        else:
            raise IntentError("not understood (see intents.py for the grammar)")

    def _group(self, name, items):
        self.g.add_node(name, kind="Group", members=items)
        for item in items:
            if item in HOSTS:
                ip, mac = HOSTS[item][0], HOSTS[item][1]
                self.planned_mac[ip] = mac
                self.g.add_node(f"mac:{mac}", kind="Device", host=item, planned_ip=ip)
                self.g.add_edge(f"mac:{mac}", name, rel="MEMBER_OF")
            elif re.fullmatch(r"\d+\.\d+\.\d+\.\d+/\d+", item):
                self.ranges.setdefault(name, []).append(ipaddress.ip_network(item, strict=False))
            elif m := re.fullmatch(r"(\d+\.\d+\.\d+\.)(\d+)-(\d+)", item):
                for last in range(int(m.group(2)), int(m.group(3)) + 1):
                    self._member(m.group(1) + str(last), name)
            elif re.fullmatch(r"\d+\.\d+\.\d+\.\d+", item):
                self._member(item, name)
            elif item in self.g and self.g.nodes[item].get("kind") == "Group":
                self.g.add_edge(item, name, rel="SUBGROUP_OF")     # nested group
            else:
                raise IntentError(f"unknown host, address or group {item!r}")

    def _member(self, ip, group):
        self.g.add_node(ip, kind="Device")
        self.g.add_edge(ip, group, rel="MEMBER_OF")

    def _policy(self, src, dst_spec, action, text, min_trust=None):
        dst, _, svc = dst_spec.partition(":")
        for grp in (src, dst):
            if grp not in self.g:
                raise IntentError(f"unknown group {grp!r} (define it with 'group {grp} = ...')")
        if svc and svc not in self.services:
            raise IntentError(f"unknown service {svc!r} (define it with 'service {svc} = <ports>')")
        self.g.add_edge(src, dst, rel="POLICY", action=action, service=svc or None,
                        min_trust=min_trust, text=text)

    # ── query ───────────────────────────────────────────────────────────────────────
    def groups_of(self, ip, mac=None):
        """Groups of the device seen at (ip, mac): its MAC's groups if it is a named host, plus any
        groups that contain the address itself. With no MAC, a named host's planned address is used."""
        found = {ANY}
        mac = mac or self.planned_mac.get(ip)
        stack = [n for n in (ip, f"mac:{mac}" if mac else None) if n and n in self.g]
        if stack:
            while stack:
                n = stack.pop()
                for _, grp, d in self.g.out_edges(n, data=True):
                    if d["rel"] in ("MEMBER_OF", "SUBGROUP_OF") and grp not in found:
                        found.add(grp)
                        stack.append(grp)
        addr = ipaddress.ip_address(ip)
        for grp, nets in self.ranges.items():
            if any(addr in n for n in nets):
                found.add(grp)
        return found

    def match(self, src_ip, dst_ip, dport, src_mac=None, dst_mac=None):
        """Every intent that governs this flow, as (action, min_trust, intent text)."""
        sg, dg = self.groups_of(src_ip, src_mac), self.groups_of(dst_ip, dst_mac)
        out = []
        for u, v, d in self.g.edges(data=True):
            if d.get("rel") != "POLICY" or v not in dg:
                continue
            svc_ok = d["service"] is None or dport in self.services[d["service"]]
            if d["action"] == "only":
                # violated when a NON-member reaches the protected destination/service
                if svc_ok and u not in sg:
                    out.append(("deny", None, d["text"]))
            elif u in sg and svc_ok:
                out.append((d["action"], d["min_trust"], d["text"]))
        return out

    def members(self, group):
        """Members of a group (with nested subgroups): device IPs, "mac:..." devices and networks."""
        ips, nets, seen, stack = set(), [], set(), [group]
        while stack:
            grp = stack.pop()
            if grp in seen:
                continue
            seen.add(grp)
            nets += self.ranges.get(grp, [])
            for u, _, d in self.g.in_edges(grp, data=True):
                if d["rel"] == "MEMBER_OF":
                    ips.add(u)
                elif d["rel"] == "SUBGROUP_OF":
                    stack.append(u)
        return sorted(ips) + [str(n) for n in nets]

    def static_denies(self):
        """deny / isolate intents as explicit (src, dst, ports, text) drop rules, for switches where
        traffic never reaches the controller (e.g. floor-to-floor via distribution). src / dst is an
        address or network, "mac:..." for a named machine, or None (= any)."""
        rules = []
        for u, v, d in self.g.edges(data=True):
            if d.get("rel") != "POLICY" or d["action"] != "deny":
                continue
            ports = sorted(self.services[d["service"]]) if d["service"] else None
            for s in (self.members(u) if u != ANY else [None]):
                for t in (self.members(v) if v != ANY else [None]):
                    rules.append((s, t, ports, d["text"]))
        return rules

    def summary(self):
        groups = [n for n, a in self.g.nodes(data=True) if a.get("kind") == "Group" and n != ANY]
        devices = sum(1 for _, a in self.g.nodes(data=True) if a.get("kind") == "Device")
        policies = sum(1 for *_, d in self.g.edges(data=True) if d.get("rel") == "POLICY")
        return {"groups": len(groups), "devices": devices, "policy_edges": policies, "intents": self.lines}


def load(path):
    from pathlib import Path
    p = Path(path)
    return IntentGraph(p.read_text()) if p.exists() else IntentGraph()
