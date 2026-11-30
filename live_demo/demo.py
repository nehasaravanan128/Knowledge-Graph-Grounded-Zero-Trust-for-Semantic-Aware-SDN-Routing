"""Mininet network + scenarios for the live KG-Zero-Trust demo. Run as root (system python3):

    sudo python3 demo.py test       # build the 39-host network, check connectivity, exit
    sudo python3 demo.py collect    # benign + attack traffic for training (controller in collect mode)
    sudo python3 demo.py demo       # the narrated live demo (controller in enforce mode)
    sudo python3 demo.py cli        # build the network and drop into the Mininet CLI

The controller (run_controller.py) must already be listening on 127.0.0.1:6653.
"""
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

from mininet.link import TCLink
from mininet.log import setLogLevel
from mininet.net import Mininet
from mininet.node import OVSSwitch, RemoteController

from network_plan import HOSTS, ROLES_BENIGN, SWITCH_LINKS, SWITCHES, host_link

HERE = Path(__file__).parent
LOGDIR = "/tmp/kgzt_benign"
# every legitimate host runs benign.sh with its role (office, admin, iot, customer, partner)
BENIGN = {name: role for name, (ip, mac, sw, role) in HOSTS.items() if role in ROLES_BENIGN}
SERVICES = {"db": "tcp 3306 'mysql 8.0 ready'", "sshsrv": "tcp 22 'SSH-2.0-OpenSSH_8.9'",
            "files": "tcp 445 'SMB ready'", "mail": "tcp 25 '220 mail ESMTP'",
            "printer": "tcp 9100 'PJL READY'", "dns": "dns"}


def build():
    net = Mininet(controller=None, switch=OVSSwitch, link=TCLink, autoSetMacs=False, build=False)
    net.addController("c0", controller=RemoteController, ip="127.0.0.1", port=6653)
    sw = {name: net.addSwitch(name, dpid=f"{dpid:016x}", protocols="OpenFlow13")
          for name, dpid in SWITCHES.items()}
    ids_ip, ids_mac = HOSTS["ids"][:2]
    net.addLink(net.addHost("ids", ip=ids_ip + "/32", mac=ids_mac), sw["s1"])  # first link: s1-eth1
    for a, b, bw, delay in SWITCH_LINKS:
        net.addLink(sw[a], sw[b], bw=bw, delay=delay)
    for name, (ip, mac, switch, role) in HOSTS.items():
        if name != "ids":
            net.addLink(net.addHost(name, ip=ip + "/32", mac=mac), sw[switch], **host_link(name))
    net.build()
    net.start()
    for h in net.hosts:   # one flat Ethernet: every address is on-link
        h.cmd(f"ip route add default dev {h.defaultIntf()}")
        h.cmd("sysctl -qw net.ipv6.conf.all.disable_ipv6=1")
    start_services(net)
    return net


def start_services(net):
    site = ("mkdir -p /tmp/www && cd /tmp/www && echo '<h1>Company web</h1>' > index.html "
            "&& head -c 300000 /dev/urandom > big.bin")
    for name in ("web", "web2"):
        net.get(name).cmd(f"{site} && python3 -m http.server 80 >/dev/null 2>&1 &")
    for name, args in SERVICES.items():
        net.get(name).cmd(f"python3 {HERE}/services.py {args} >/dev/null 2>&1 &")
    time.sleep(2)


def wait_for_controller(net, timeout=60):
    for _ in range(timeout):
        if all(s.connected() for s in net.switches):
            return True
        time.sleep(1)
    return False


def start_benign(net, hosts=BENIGN):
    """Start everyday traffic on the given hosts (names; roles come from the network plan)."""
    os.makedirs(LOGDIR, exist_ok=True)
    for name in hosts:
        role = HOSTS[name][3] if HOSTS[name][3] in ROLES_BENIGN else "office"
        net.get(name).cmd(f"bash {HERE}/benign.sh {role} {LOGDIR}/{name}.log >/dev/null 2>&1 &")


def benign_report():
    """How did legitimate users fare? Every request benign.sh made is logged ok/fail."""
    ok, total, per = 0, 0, defaultdict(lambda: [0, 0])
    for f in Path(LOGDIR).glob("*.log"):
        for line in f.read_text().splitlines():
            parts = line.split()
            if len(parts) == 3:
                good = parts[2] == "ok"
                ok, total = ok + good, total + 1
                per[parts[1]][0] += good
                per[parts[1]][1] += 1
    print(f"\nLEGITIMATE USERS: {ok}/{total} requests succeeded "
          f"({100 * ok / max(total, 1):.1f}%) | " +
          ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(per.items())), flush=True)


def stop_bg(host):
    host.cmd("kill %% 2>/dev/null; pkill -P $$ 2>/dev/null; true")


def web_ok(host, n=5):
    """How many of n web requests from host succeed."""
    out = host.cmd(f"for i in $(seq {n}); do curl -s -o /dev/null -w '%{{http_code}} ' --max-time 2 "
                   f"http://192.168.3.10/; done")
    return out.split().count("200")


def tcp_ok(host, ip, port, n=5):
    out = host.cmd(f"for i in $(seq {n}); do nc -z -w 1 {ip} {port} && echo OK; done")
    return out.count("OK")


# ── attacks ────────────────────────────────────────────────────────────────────────
def attack_scan(h, target, ports="1-600", rate=300):
    return h.cmd(f"nmap -sS -n -Pn --max-retries 0 --min-rate {rate} -p {ports} {target} | grep -c open")


def attack_bruteforce(h, target, attempts=150, gap=0.05):
    h.cmd(f"for i in $(seq {attempts}); do echo 'root:guess'$i | nc -w 1 {target} 22 >/dev/null 2>&1; "
          f"sleep {gap}; done")


def attack_synflood(h, target, seconds=15, interval_us=4000, spoof=False):
    h.cmd(f"timeout {seconds} hping3 -q -S -p 80 -i u{interval_us} "
          f"{'--rand-source ' if spoof else ''}{target} >/dev/null 2>&1")


def attack_ext_db(h, n=20):
    h.cmd(f"for i in $(seq {n}); do echo 'SELECT * FROM users' | nc -w 1 192.168.20.50 3306 >/dev/null; "
          f"sleep 0.3; done")


def attack_telnet(h, n=5):
    h.cmd(f"for i in $(seq {n}); do echo 'login' | nc -w 1 192.168.3.10 23 >/dev/null; sleep 0.5; done")


# ── modes ──────────────────────────────────────────────────────────────────────────
def test(net):
    print("controller connected:", wait_for_controller(net))
    print("ping pc1 -> web:", net.get("pc1").cmd("ping -c 2 -W 1 192.168.3.10 | tail -2"))
    print("web from pc1, ok/5:", web_ok(net.get("pc1")))
    print("db from pc2, ok/3:", tcp_ok(net.get("pc2"), "192.168.20.50", 3306, 3))
    print("customer1 web ok/5:", web_ok(net.get("customer1")))
    start_benign(net)
    time.sleep(20)
    print(net.get("s1").cmd("ovs-ofctl -O OpenFlow13 dump-flows s1 | head -20"))


def collect(net, rounds=3):
    """Labelled training traffic: attackers only attack, everyone else only behaves.
    Rates and targets are randomised so the model does not memorise one setting."""
    wait_for_controller(net)
    start_benign(net)
    ins, ext = net.get("insider"), net.get("extatk")
    for r in range(rounds):
        print(f"[collect] round {r + 1}/{rounds}: benign only"); time.sleep(25)
        tgt = random.choice(["192.168.20.50", "192.168.20.60", "192.168.3.10"])
        print("[collect] port scan of", tgt); attack_scan(ins, tgt, f"1-{random.randint(200, 900)}",
                                                          random.choice([100, 300, 800])); time.sleep(8)
        print("[collect] brute force"); attack_bruteforce(ext, "192.168.20.60", random.randint(60, 200),
                                                          random.choice([0.02, 0.05, 0.1])); time.sleep(8)
        print("[collect] SYN flood"); attack_synflood(ins, "192.168.3.10", 12, random.choice([2000, 5000, 10000]))
        time.sleep(8)
        print("[collect] spoofed SYN flood"); attack_synflood(ext, "192.168.3.10", 10,
                                                              random.choice([3000, 6000]), spoof=True)
        time.sleep(8)
        print("[collect] external DB access + telnet"); attack_ext_db(ext, random.randint(10, 30))
        attack_telnet(ext); time.sleep(8)
    print("[collect] done")


def say(msg):
    print(f"\n\033[1m=== {msg}\033[0m", flush=True)


def demo(net):
    pc1, newpc, ins, ext = net.get("pc1"), net.get("newpc"), net.get("insider"), net.get("extatk")
    say("Connecting switches to the Zero Trust controller")
    print("connected:", wait_for_controller(net))
    say("Phase 1 - normal office day (30 s). Watch trust scores rise on the dashboard.")
    start_benign(net)
    time.sleep(30)
    print(f"  pc1 web requests ok: {web_ok(pc1)}/5")

    say("Phase 2 - insider 192.168.20.30 port-scans the database server")
    print("  before: insider can reach db:3306 ->", tcp_ok(ins, "192.168.20.50", 3306, 3), "/3")
    print("  open ports nmap found:", attack_scan(ins, "192.168.20.50", "1-700", 200).strip())
    time.sleep(6)
    print("  after:  insider can reach db:3306 ->", tcp_ok(ins, "192.168.20.50", 3306, 3), "/3",
          "| insider web ->", web_ok(ins, 3), "/3")
    print(f"  meanwhile pc1 web requests ok: {web_ok(pc1)}/5")

    say("Phase 3 - outside attacker brute-forces SSH")
    attack_bruteforce(ext, "192.168.20.60", 120, 0.03)
    time.sleep(4)
    print("  attacker SSH attempts now getting through:", tcp_ok(ext, "192.168.20.60", 22, 5), "/5")

    say("Phase 4 - spoofed-source SYN flood on the web server (15 s)")
    attack_synflood(ext, "192.168.3.10", 15, 3000, spoof=True)
    time.sleep(3)
    print(f"  customers still served: customer1 web ok {web_ok(net.get('customer1'))}/5")

    say("Phase 5 - DHCP gives the insider's IP 192.168.20.30 to a NEW, innocent PC")
    ins.cmd("ip link set insider-eth0 down")
    newpc.setIP("192.168.20.30/32")
    newpc.cmd("ip route add default dev newpc-eth0")
    for h in net.hosts:
        h.cmd("ip neigh flush all")
    newpc.cmd("ping -c 1 -W 1 192.168.3.10 >/dev/null")
    print("  newpc now has", newpc.IP(), "with its own MAC", newpc.MAC())
    print(f"  newpc web requests ok: {web_ok(newpc)}/5   (same IP as the quarantined insider)")
    print("  newpc -> db:3306 (new device = cold start, probation):",
          tcp_ok(newpc, "192.168.20.50", 3306, 3), "/3")
    start_benign(net, {"newpc": BENIGN["pc1"]})
    time.sleep(15)
    print(f"  after 15 s of normal use, newpc web ok: {web_ok(newpc)}/5")

    say("Phase 6 - how the core switch is programmed now")
    print(net.get("s1").cmd("ovs-ofctl -O OpenFlow13 dump-flows s1 | grep -E 'priority=(90|95)' | "
                            "sed 's/cookie=[^ ]* //; s/duration=[^ ]* //'"))
    print("  Inspection host received", ids_received(net), "mirrored packets during the demo")
    say("Demo finished - full audit log in live_demo/output/")


def ids_received(net):
    """Packets delivered to the inspection host's NIC (the mirror port), from the kernel counter."""
    return int(net.get("ids").cmd("cat /sys/class/net/ids-eth0/statistics/rx_packets").strip() or 0)


def ping_ok(host, ip, n=3):
    return host.cmd(f"ping -c {n} -W 1 -i 0.3 {ip} | grep -c 'bytes from'").strip()


def intents(net):
    """Check every intent in intents.txt with ordinary connection attempts, while the office works."""
    wait_for_controller(net)
    start_benign(net)
    say("Warm-up: 40 s of normal office traffic so devices build trust")
    time.sleep(40)
    g = net.get
    checks = [
        ("isolate guests from databases", "customer1 -> db:3306", tcp_ok(g("customer1"), "192.168.20.50", 3306, 3), "0/3"),
        ("isolate finance from engineering", "pc7 (finance) ping pc1 (engineering)", ping_ok(g("pc7"), "192.168.20.11"), "0/3"),
        ("  ...other floors unaffected", "pc7 (finance) ping pc12 (floor 3)", ping_ok(g("pc7"), "192.168.20.41"), "3/3"),
        ("only admins may reach shell:ssh", "pc1 -> sshsrv:22", tcp_ok(g("pc1"), "192.168.20.60", 22, 3), "0/3"),
        ("  ...admins still can", "admin1 -> sshsrv:22", tcp_ok(g("admin1"), "192.168.20.60", 22, 3), "3/3"),
        ("only fileshare_users may reach fileshare", "customer1 -> files:445", tcp_ok(g("customer1"), "192.168.20.80", 445, 3), "0/3"),
        ("  ...staff still can", "pc2 -> files:445", tcp_ok(g("pc2"), "192.168.20.80", 445, 3), "3/3"),
        ("databases requires trust >= 0.8", "pc2 (trusted) -> db:3306", tcp_ok(g("pc2"), "192.168.20.50", 3306, 3), "3/3"),
    ]
    say("Intent checks (result / expected)")
    for intent, test, got, want in checks:
        got = f"{got}/3"
        print(f"  {'PASS' if got == want else 'FAIL'}  {intent:42s} {test:40s} {got} (expected {want})")
    g("partner").cmd("pkill -f benign.sh")                 # measure only the test requests below
    time.sleep(2)
    before = ids_received(net)
    g("partner").cmd("for i in 1 2 3; do curl -s -o /dev/null --max-time 2 http://192.168.3.10/; done")
    time.sleep(1)
    seen = ids_received(net) - before
    print(f"  {'PASS' if seen > 0 else 'FAIL'}  {'inspect partners -> *':42s} "
          f"{'3 partner web requests mirrored to ids':40s} {seen} packets (expected > 0)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    setLogLevel("warning")
    subprocess.run(["rm", "-rf", LOGDIR])
    net = build()
    try:
        if mode == "cli":
            from mininet.cli import CLI
            wait_for_controller(net)
            CLI(net)
        else:
            {"test": test, "collect": collect, "demo": demo, "intents": intents}[mode](net)
            benign_report()
    finally:
        net.stop()
