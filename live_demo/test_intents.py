"""Tests for the Semantic Intent Layer (intents.py) and how decide() applies it.

    python test_intents.py
"""
from pathlib import Path

from intents import IntentError, IntentGraph
from kgzt_core import decide

HERE = Path(__file__).parent
ig = IntentGraph((HERE / "intents.txt").read_text())
web = {"service": "web", "sensitivity": "LOW", "behaviour": "normal-behaviour"}
db = {"service": "db", "sensitivity": "HIGH", "behaviour": "normal-behaviour"}
remote = {"service": "remote", "sensitivity": "HIGH", "behaviour": "normal-behaviour"}
file_ = {"service": "file", "sensitivity": "HIGH", "behaviour": "normal-behaviour"}


def check(name, got, expected_path, expected_policy=None):
    path, policy, reason = got
    assert path == expected_path and (expected_policy is None or policy == expected_policy), (name, got)
    print(f"  ok  {name:58s} -> {path:8s} policy {policy:<2} {reason}")


print("compiled:", ig.summary()["groups"], "groups,", ig.summary()["devices"], "devices,",
      ig.summary()["policy_edges"], "policy edges")
assert {"finance", "staff", "fileshare_users", "*"} <= ig.groups_of("192.168.20.21")   # pc7, nested groups
assert "guests" in ig.groups_of("203.0.113.7")                                       # CIDR membership

m = lambda s, d, p: ig.match(s, d, p)
check("customer -> database (isolate guests from databases)",
      decide(0.95, db, False, intents=m("203.0.113.5", "192.168.20.50", 3306)), "BLOCKED", 10)
check("database -> customer (isolation works both ways)",
      decide(0.95, web, False, intents=m("192.168.20.50", "203.0.113.5", 80)), "BLOCKED", 10)
check("finance pc7 -> engineering pc1 (isolate finance)",
      decide(0.95, web, False, intents=m("192.168.20.21", "192.168.20.11", 80)), "BLOCKED", 10)
check("office pc1 -> ssh server (only admins may reach shell:ssh)",
      decide(0.95, remote, False, intents=m("192.168.20.11", "192.168.20.60", 22)), "BLOCKED", 10)
check("admin1 -> ssh server (admin, trusted)",
      decide(0.95, remote, False, intents=m("192.168.20.17", "192.168.20.60", 22)), "DIRECT", 1)
check("outside attacker -> ssh server (not an admin)",
      decide(0.95, remote, False, intents=m("198.51.100.23", "192.168.20.60", 22)), "BLOCKED", 10)
check("customer -> file share (only fileshare_users)",
      decide(0.95, file_, False, intents=m("203.0.113.5", "192.168.20.80", 445)), "BLOCKED", 10)
check("printer -> file share (printers are fileshare_users)",
      decide(0.95, file_, False, intents=m("192.168.20.90", "192.168.20.80", 445)), "DIRECT", 1)
check("partner -> web (inspect partners -> *)",
      decide(0.95, web, False, intents=m("198.18.0.5", "192.168.3.10", 80)), "REROUTED", 12)
check("office pc1 -> database at trust 0.75 (requires >= 0.8)",
      decide(0.75, db, False, intents=m("192.168.20.11", "192.168.20.50", 3306)), "BLOCKED", 11)
check("office pc1 -> database at trust 0.90",
      decide(0.90, db, False, intents=m("192.168.20.11", "192.168.20.50", 3306)), "DIRECT", 1)
check("new device -> database at trust 0.5 (cold: probation, not drop)",
      decide(0.50, db, True, intents=m("192.168.20.99", "192.168.20.50", 3306)), "REROUTED", 9)
check("customer -> web (no intent applies)",
      decide(0.95, web, False, intents=m("203.0.113.5", "192.168.3.10", 80)), "DIRECT", 1)
flood = dict(web, behaviour="one-sided-flood")
check("admin flooding web (behaviour beats intent and trust)",
      decide(0.99, flood, False, intents=m("192.168.20.17", "192.168.3.10", 80)), "BLOCKED", 7)

# Group membership follows the machine (MAC), not the address DHCP gave it
from network_plan import HOSTS
mac = lambda h: HOSTS[h][1]
FILES, F = "192.168.20.80", mac("files")
check("newpc moved to the insider's IP .30, own MAC (still staff)",
      decide(0.95, file_, False, intents=ig.match("192.168.20.30", FILES, 445, mac("newpc"), F)), "DIRECT", 1)
check("insider's own MAC at .30 (never in any group)",
      decide(0.95, file_, False, intents=ig.match("192.168.20.30", FILES, 445, mac("insider"), F)), "BLOCKED", 10)
check("unknown machine handed newpc's old IP .99 (inherits nothing)",
      decide(0.95, file_, False, intents=ig.match("192.168.20.99", FILES, 445, "02:aa:bb:cc:dd:ee", F)),
      "BLOCKED", 10)
check("pc7 moved to a new IP is still finance (isolated from pc1)",
      decide(0.95, web, False, intents=ig.match("192.168.20.200", "192.168.20.11", 80, mac("pc7"), mac("pc1"))),
      "BLOCKED", 10)
assert "guests" in ig.groups_of("203.0.113.7", "02:aa:bb:cc:dd:ee")                  # CIDR still by address
assert any(s == f"mac:{mac('pc7')}" for s, *_ in ig.static_denies())                  # switch rules by MAC
print("  ok  static deny rules match named machines by MAC")

for bad in ["isolate guests from nowhere", "group x = no-such-host", "only admins may reach shell:telnet",
            "please be secure"]:
    try:
        IntentGraph(bad)
        raise AssertionError(f"accepted bad intent {bad!r}")
    except IntentError as e:
        print("  ok  rejected:", e)
print("all intent tests passed")
