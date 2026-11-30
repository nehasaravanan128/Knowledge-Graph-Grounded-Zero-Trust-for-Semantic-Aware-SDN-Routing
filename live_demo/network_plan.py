"""The demo enterprise network. Shared by the Mininet script, the controller and the trainer.

                                   ┌── s21 floor 1 (7 hosts)
                 s20 office ───────┼── s22 floor 2 (7 hosts)
                 distribution      └── s23 floor 3 (7 hosts)
                      │ 1 Gb
    ids ── s1 CORE (policy enforcement point) ── s3 server room (db, ssh, dns, file)
                      │ 1 Gb            └─ 1 Gb ── s6 DMZ (web, web2, mail)
                      │ 100 Mb WAN, 5 ms
                 s4 internet border ── customers, partner, outside attackers (10-40 ms away)

All hosts share one flat Ethernet segment with an on-link default route, so addresses from
different "networks" talk without routers - the realism is in the switch hierarchy, the link
speeds and latencies, and the traffic mix.
"""

ROLES_BENIGN = {"office", "admin", "iot", "customer", "partner"}


def _mac(ip):
    return "02:00:" + ":".join(f"{int(o):02x}" for o in ip.split("."))


_PLAN = []      # (name, ip, switch, role); pc1-3, customer1-2, insider, extatk, newpc keep the
                # names and addresses the demo scenarios use
for sw, first, ips in [("s21", 1, range(11, 17)), ("s22", 7, range(21, 26)), ("s23", 12, range(41, 46))]:
    _PLAN += [(f"pc{first + k}", f"192.168.20.{i}", sw, "office") for k, i in enumerate(ips)]
_PLAN += [
    ("admin1",  "192.168.20.17", "s21", "admin"),
    ("admin2",  "192.168.20.27", "s22", "admin"),
    ("insider", "192.168.20.30", "s22", "attacker"),     # malicious employee
    ("newpc",   "192.168.20.99", "s23", "office"),       # later receives the insider's IP
    ("printer", "192.168.20.90", "s23", "iot"),
    ("db",      "192.168.20.50", "s3", "server"),
    ("sshsrv",  "192.168.20.60", "s3", "server"),
    ("dns",     "192.168.20.2",  "s3", "server"),
    ("files",   "192.168.20.80", "s3", "server"),
    ("web",     "192.168.3.10",  "s6", "server"),
    ("web2",    "192.168.3.11",  "s6", "server"),
    ("mail",    "192.168.3.25",  "s6", "server"),
    ("partner", "198.18.0.5",    "s4", "partner"),
    ("extatk",  "198.51.100.23", "s4", "attacker"),      # outside attacker
    ("ids",     "192.168.99.1",  "s1", "inspection"),
]
_PLAN += [(f"customer{i - 4}", f"203.0.113.{i}", "s4", "customer") for i in range(5, 13)]

HOSTS = {name: (ip, _mac(ip), sw, role) for name, ip, sw, role in _PLAN}

SWITCHES = {"s1": 1, "s20": 20, "s21": 21, "s22": 22, "s23": 23, "s3": 3, "s4": 4, "s6": 6}
# (a, b, bandwidth Mbit/s, delay)
SWITCH_LINKS = [("s20", "s1", 1000, "1ms"), ("s21", "s20", 1000, "1ms"), ("s22", "s20", 1000, "1ms"),
                ("s23", "s20", 1000, "1ms"), ("s3", "s1", 1000, "1ms"), ("s6", "s1", 1000, "1ms"),
                ("s4", "s1", 100, "5ms")]


def host_link(name):
    """Access link for a host: desktops 100 Mb, servers 1 Gb, internet hosts slower and farther."""
    ip, mac, sw, role = HOSTS[name]
    if sw == "s4":
        return {"bw": 50, "delay": f"{10 + (sum(map(int, ip.split('.'))) % 30)}ms"}
    if role == "server":
        return {"bw": 1000, "delay": "0.2ms"}
    return {"bw": 100, "delay": "0.5ms"}


CORE_DPID = 1
INSPECTION_PORT_NAME = "s1-eth1"            # ids is the first link added to s1
ATTACKER_MACS = {mac for ip, mac, sw, role in HOSTS.values() if role == "attacker"}
INTERNAL_PREFIX = "192.168."
