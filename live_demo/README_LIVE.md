# Live demo: KG-grounded Zero Trust on a real SDN (Mininet + Open vSwitch + os-ken)

Everything runs inside WSL2 Ubuntu. Commands below are typed in the **Ubuntu** terminal, from this folder:

```
cd /mnt/c/Users/nehas/OneDrive/Desktop/CN/live_demo
```

## The network

```
 pc1 pc2 pc3 insider newpc        web db sshsrv dns          customer1 customer2 extatk
          \  |  /                      \ | /                        \  |  /
            s2 (office) ───────── s1 (core) ───────── s4 (border)
                                  /    \
                          ids (inspection)  s3 (servers)
```

`s1` is the policy enforcement point. Every new IPv4 connection is sent to the controller, which
installs one OpenFlow rule per connection and reads its counters back every 2 seconds.

| Layer | In the live system |
|---|---|
| 1 Telemetry | per-connection OpenFlow counters (packets, bytes, duration, rates, reply traffic) |
| 2 Knowledge Graph | NetworkX graph of devices (IP@MAC) and flows; fan-out, fan-in, IPs-per-MAC |
| 3 Trust | MLP trained on this network's traffic -> flow trust; device trust is time-decayed with a neutral 0.5 prior |
| 4 Semantics | service, sensitivity, behaviour tags (scan, flood, brute force, spoofing, external DB, Telnet) |
| 5 Policy | the ordered policy table from the slides + Policy 9 cold-start probation |
| 6 Enforcement | `NORMAL` forward, mirror to `ids` + forward, drop, device quarantine (match IP **and** MAC) |

## Run it

```
bash run_test.sh demo enforce               # starts the controller + runs the narrated scenario (~3 min)
```

Dashboard: in a second Ubuntu terminal run `python3 -m http.server 8000 -d www`, then open
http://localhost:8000 in Windows.

Other modes: `sudo python3 demo.py cli` (Mininet prompt; try `pc1 curl 192.168.3.10`),
`sudo python3 demo.py test` (connectivity check).

## Retrain the trust model on this network

```
bash start_controller.sh collect
sudo python3 demo.py collect                # about 7 minutes of labelled benign + attack traffic
~/kgzt-venv/bin/python train_live_model.py  # writes models/live_trust_model.joblib
```

## What the demo shows

1. **Normal day.** Devices start cold at trust 0.5. A new device touching the database is first
   mirrored to inspection (probation), then trust grows.
2. **Insider port scan.** Fan-out in the graph -> `port-scan` -> flows dropped, device quarantined.
3. **SSH brute force.** Many connections to one service -> `brute-force-attempt` -> blocked.
4. **Spoofed SYN flood.** One MAC sending from hundreds of IPs -> `ip-spoofing` -> the whole NIC
   is dropped, and customers keep being served.
5. **DHCP reassignment.** The insider leaves and `newpc` (a different MAC) gets 192.168.20.30.
   The quarantine rule matches IP **and** MAC, so `newpc` is not blocked and starts at the neutral prior.

## Results (last full run, output/demo_run.txt and output/audit_log_enforce_*.csv)

| Phase | Result |
|---|---|
| Insider port scan | nmap found 0 open ports; insider then cut off (DB 0/3, web 0/3); pc1 unaffected 5/5 |
| SSH brute force | 0/5 attacker connections get through; attacker quarantined |
| Spoofed SYN flood | whole NIC dropped by MAC (~3,900 packets); customers still served 5/5 |
| DHCP reassignment | newpc on the insider's IP: web 5/5, DB 3/3, while the insider's IP+MAC drop rule is still installed |
| Legitimate traffic | 0 flows blocked across pc1-3, newpc, customers |

Trust model (train_live_model.py, held-out 30 s blocks): F1 1.000 with Knowledge-Graph context vs 0.997
flow-only; false alarms 0.1% vs 0.9%. The graph features are what keep benign SSH separate from brute force.

Design lessons found while testing live (all fixed):
- Do not re-score a flow after blocking it: its counters then show the drop, which looks like an
  attack and drives the device's trust down (a feedback loop).
- Decide on flow evidence combined with device history (`effective_trust`, 25% flow / 75% device):
  one connection alone cannot tell an admin's SSH session from a brute-force attempt.
- Rates need at least a second of observation; a flow polled milliseconds after it starts looks like a flood.

## Bigger network + ablation (39 hosts, 8 switches, shaped links)

The network now has a core switch, an office distribution switch, three office floors, a server room
(db, ssh, dns, files), a DMZ (web, web2, mail) and an internet border (8 customers, a partner,
attackers). Desktop links are 100 Mb at 0.5 ms, the backbone 1 Gb, the WAN 100 Mb at 5 ms, and
internet hosts are 10-40 ms away. 30 legitimate hosts run `benign.sh`
(web, DNS, file shares, mail, printing, DB, admin SSH) and log every request as ok/fail.

Trust model on this network (held-out 30 s blocks): false alarms 6.3% flow-only -> 1.8% with
knowledge-graph context (F1 0.988 -> 0.997).

Same live demo against five versions, 3 interleaved rounds each (`bash run_ablation.sh 3`, then
`python summarize_ablation.py`; per-run numbers in output/ablation_runs.csv). Mean, with (min-max)
where the runs differed:

| | No security | Rules only | Learned, flow only | Learned + KG | Full system |
|---|---|---|---|---|---|
| Insider still reaches DB after scan (of 3) | 3 | 0 | 0 | 0 | 0 |
| SSH brute force getting through (of 5) | 5 | **2 (0-4)** | 0 | 0 | 0 |
| Customers served during spoofed flood (of 5) | 5 | 5 | 5 | 5 | 5 |
| newpc on reused IP, web (of 5) | 5 | 5 | 5 | 5 | 5 |
| Legitimate requests succeeded | 100% | 99.3% | 100% | 100% | 100% |
| Legitimate flows blocked by policy | 0 | **21.7 (20-24)** | 0 | 0 | 0 |
| Share of blocks from behaviour rules | - | 96.4% | 0% | 0% | 99.7% |

What this shows:
- Learning matters: with nothing learned, brute force got through in 2 of 3 runs (up to 4 of 5
  attempts) and 20-24 legitimate file-share/DB flows were blocked in every run. Every learned
  version stopped all attacks in all 3 runs and blocked no legitimate flow.
- Rules-only false blocks are Policy 4 (trust 0.4-0.7 to a HIGH-sensitivity service): the hand-tuned
  trust score lands in that band for normal file-share and DB traffic; the learned score does not.
- The behaviour rules are not needed to stop these attacks - the learned versions without them
  stop everything - but in the full system they fire first and make 99.7% of the blocks.
- The knowledge graph's benefit is clear offline (false alarms 6.3% -> 1.8%) but not visible in these
  live outcomes: flow-only and graph versions both scored perfectly.
- The earlier single run showed 19 false blocks for the full system; 3 repeats showed 0, 0, 0 -
  that single run was noise, which is why the repeats matter.
- Not measured: the spoofed flood was too weak to hurt customers even with no security, and the
  demo's scan count is meaningless (scans 1-700, DB is on 3306). Only 3 runs per version.

## A real GNN (GraphSAGE) in the controller

`gnn.py` is a trained graph neural network (PyTorch Geometric), replacing the earlier "graph MLP"
(which averaged neighbour features once, up front, and was not a learned GNN). Nodes are device IPs
plus network-card (MAC) nodes linked to every IP they use; edges are flows carrying only their own
counters. A learned edge encoder, two GraphSAGE message-passing layers and a scoring head produce
P(attack) per flow. No hand-made neighbourhood features go in.

Training (`train_live_gnn.py`): every controller poll is one graph snapshot of the last 10 s;
held-out 30 s blocks. F1 0.997, false alarms 2.6% (flow features only: 6.3%; MLP with hand-made
graph features: 1.8%). Controller versions: `KGZT_CONFIG=gnn` (GNN + behaviour rules) and
`gnn_no_rules`; 3 live rounds each:

| | Learned + KG (MLP) | Full system (MLP) | GNN only | GNN + rules |
|---|---|---|---|---|
| Brute force getting through (of 5) | 0 | 0 | 0 | 0 |
| Insider still reaches DB (of 3) | 0 | 0 | 0 | 0 |
| Legitimate flows blocked, per run (batch 1) | 0, 0, 0 | 0, 0, 0 | 1, 1, **27** | 0, **38**, 0 |
| Legitimate flows blocked, per run (batch 2) | | | 0, 0, 0 | **11**, 0, 0 |
| Legitimate requests succeeded | 100% | 100% | 100% | 99.9-100% |

The GNN stopped every attack in all 12 live runs. In 3 of the 12 runs it also blocked 11-38
legitimate flows to HIGH-sensitivity servers (DB, SSH, file share); the MLP versions never did.

What we found when investigating (`compare_gnn_variants.py`, controller debug log `KGZT_DEBUG=1`):
- It is not guilt by association with attacked servers. Offline, three designs - the original,
  a source-centric scoring head, and message passing only along NIC->IP links - all had the same
  ~5% false-alarm rate on legitimate flows to an attacked server (2-2.6% overall), and the live
  false blocks happened in quiet periods, not during attacks.
- The cause is a brief whole-graph "panic": for a few polls (about 8 s in one run), the GNN scored
  almost every flow in the network as an attack (mean P(attack) 0.4-0.8, DNS and web flows from
  long-trusted office PCs at 0.99-1.0), then returned to normal. The graph itself looked ordinary
  (67 nodes, 160-240 flows). The exact trigger is not yet identified.
- The device-history blend (75% device trust) absorbed most of it: only flows to HIGH-sensitivity
  services, which need 0.7, were blocked. Users' requests still succeeded because retries opened
  new connections.
- The model was not changed between the batches; batch 2's lower count is run-to-run variation,
  not a fix.

### Panic guard and evidence-based cold start (batch 3)

- **Panic guard** (`_panic_guard` in the controller): if at least 3, and at least half, of the
  long-trusted devices (trust >= 0.8, 10+ observations) active in a poll are suddenly scored as
  attackers, that poll's GNN output is treated as a model failure. Those devices are decided from
  their own history, and the bad scores are not fed into their trust. New or untrusted devices keep
  their GNN score; behaviour rules still apply. The fallback is capped at 6 consecutive polls (12 s)
  so a real, coordinated compromise is not hidden. Tested in `test_controller_logic.py`.
- **Cold start = little recent evidence**, not few past observations. Found when the laptop slept
  through a run: every device's trust faded to 0.5 during the 4-hour gap, but devices were not
  "cold", so probation did not apply and 51 legitimate flows to HIGH-sensitivity servers were
  dropped. A device whose history has faded now goes back on probation (inspected, not dropped).
  That sleep-affected run was discarded and rerun (output/gnn_sleep_affected/).

| Batch 3 (guard + cold-start fix) | GNN only | GNN + rules |
|---|---|---|
| Brute force getting through (of 5) | 0, 0, 0 | 0, 0, 0 |
| Insider still reaches DB (of 3) | 0, 0, 0 | 0, 0, 0 |
| Legitimate flows blocked, per run | 2, 0, 0 | 0, 0, 0 |
| Legitimate requests succeeded | 99.9-100% | 100% |
| Panics the guard had to catch | 0 | 0 |

The whole-graph panic did not recur in these 6 runs (GNN debug log: 1 known-good flow distrusted
in 636 polls), so the guard was never needed live; it is verified by the unit test, not by a
live catch. Across all 18 GNN runs, the GNN stopped every attack.

On InSDN the same GNN design is the best model on the past->future test (F1 0.995 vs 0.950), see
prototype_demo/README.txt.

## Semantic Intent Layer (Objective 3)

Operators write policy as intent in `intents.txt`; `intents.py` compiles it into the Knowledge Graph:
groups become Group nodes, devices get MEMBER_OF edges (by host name, IP, IP range or CIDR; groups
can nest), and every intent becomes a POLICY edge between groups. For each flow the controller walks
device -> its groups -> POLICY edges -> destination's groups, so every decision names the intent line
that produced it (audit log, policies 10-12).

```
isolate guests from databases          only admins may reach shell:ssh
isolate finance from engineering       only fileshare_users may reach fileshare
inspect partners -> *                  databases requires trust >= 0.8
```

Order of evaluation: dangerous behaviour (7) -> deny / isolate / only-may-reach (10) ->
trust x sensitivity with probation (1-6, 9) -> `requires trust >= X` (11) -> `inspect` (12).
Deny and isolate intents are also compiled up front into drop rules on every non-core switch (62 rules
each), because floor-to-floor traffic goes through the distribution switch and never reaches the core.

Verified: `python test_intents.py` (14 decisions + 4 malformed intents rejected) and live with
`bash run_test.sh intents enforce`:

| Intent | Live check | Result |
|---|---|---|
| isolate guests from databases | customer1 -> db:3306 | 0/3 (blocked) |
| isolate finance from engineering | pc7 ping pc1 / pc7 ping pc12 | 0/3 / 3/3 |
| only admins may reach shell:ssh | pc1 -> ssh / admin1 -> ssh | 0/3 / 3/3 |
| only fileshare_users may reach fileshare | customer1 -> files / pc2 -> files | 0/3 / 3/3 |
| databases requires trust >= 0.8 | trusted pc2 -> db | 3/3 |
| inspect partners -> * | 3 partner web requests | 32 packets mirrored to ids |

Legitimate users: 99.3% of requests succeeded; the misses are DB requests from devices whose trust
had not yet reached the 0.8 the intent demands - the cost of the stricter rule, visible in the audit
log as policy 11. The ablation tables above were measured before intents were added.

Fixed on the way: the inspection host's packet capture (tcpdump) was not actually running, so the
earlier demos' "6 mirrored packets" came from a stale file. Mirroring itself worked; it is now
measured with the inspection NIC's packet counter.

## Honest limits

- Hosts share one flat Ethernet segment, and "reroute to inspection" is a mirror (copy to `ids`
  + forward), not an in-line DPI box.
- The model is trained and demonstrated on the same small network with the same attack tools,
  so its scores here are optimistic. The InSDN results in `prototype_demo/` are the generalisation story.
- Device identity uses the MAC the switch sees. An attacker who also spoofs its MAC looks like
  a new device, but it starts at the neutral prior, not trusted, and the behaviour rules still apply.
