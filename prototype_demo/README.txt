KG-ZT-SDN prototype demo (kg_builder.py on a synthetic demo dataset)
====================================================================

What is in here
  demo_data/                   the demo dataset: Normal_data.csv, OVS.csv, metasploitable-2.csv
                               (2,000 flows each, InSDN column names, SYNTHETIC - invented traffic)
  make_demo_data.py            the script that made demo_data/ (run it again to recreate it)
  kg_builder_demo.py           your kg_builder.py, unchanged except the 3 file paths
  kg_builder_demo_fixed.py     same, plus the column-list fix on line 23 (behaviour tags work)
  run_original/, run_fixed/    saved output of each: output.txt, flow_rules.csv, audit_log.csv

How to run (VS Code terminal, inside this folder)
  pip install pandas networkx matplotlib
  python kg_builder_demo_fixed.py        (recommended for the demo)
  python kg_builder_demo.py              (your original code as-is)

It prints every layer's summary and writes flow_rules.csv and audit_log.csv next to it.

What the demo network contains
  Normal: office PCs browsing, DNS lookups, app -> database, admin SSH, customers on the website,
          file shares, plus a borderline-but-legitimate monitoring/backup job (trust ~0.6)
  OVS attacks: DDoS flood on the web server, DoS from one host, port scan of the database,
          and an insider PC (192.168.20.30) scanning internal servers
  Host attacks: SSH brute force, outsider reaching MySQL, Telnet logins, data-burst exfiltration,
          botnet beaconing, ordinary-looking web attacks

Say it plainly if asked: this is a synthetic demo dataset built in the InSDN format to show every
code path; the real results come from the InSDN dataset.


LEARNED TRUST MODEL (after mid-review)
======================================

Problem found: in kg_builder.py, Layer 3 started every flow's trust score from its ground-truth
Label (Normal -> 0.9, attack -> 0.3). The score knew the answer up front, so nothing was learned
(this is the "possible label leakage" risk on slide 34).

Fix: trust_model.py learns trust from behaviour and graph context. The Label is only the target.
  - flow features: flags, rates, IAT, window sizes, direction ratios, protocol, service, origin
  - graph features: 2 hops of mean-aggregation message passing over the Knowledge Graph
    (GraphSAGE/SGC-style GNN: each flow also sees its source and destination devices and their neighbours)
  - an MLP (64-32) on top predicts P(attack); trust = 1 - P(attack)
  - every flow is scored out-of-fold (5-fold), so no flow is scored by a model trained on it

How to run
  pip install pandas networkx matplotlib scikit-learn
  python trust_model.py                  trains and evaluates; writes results/
  python kg_builder_learned.py           the full 6-layer pipeline using the learned trust score
  (on Windows, if output redirected to a file crashes on the arrow character: set PYTHONIOENCODING=utf-8)

Results on the synthetic demo data (5,000 flows; results/model_comparison.csv)
                                         accuracy precision recall  F1    ROC-AUC
  Rule-based + label base (LEAKY)         0.975    0.963     1.000  0.981  1.000
  Rule-based, no label (static baseline)  0.519    0.891     0.312  0.462  0.733
  Flat MLP (flow features only)           0.972    0.962     0.997  0.979  0.996
  Graph MLP / GNN (flow + 2-hop KG)       0.985    0.985     0.992  0.988  0.999
  GNN, unseen source devices (cold start) 0.866    0.974     0.820  0.891  0.977

  - Once the label is removed, the hand-written rules catch only 31% of attacks.
  - The graph features cut false alarms on Normal traffic from 7.8% (flat) to 3.0%.
  - Pipeline (run_learned/output.txt, Section 7): Layer 3 alone stops 99.7% of attacks and 5.2% of
    normal flows; after semantics and policy, 98.4% and 2.2%. The semantic layer cuts false alarms
    by more than half, but it also lets 44 attacks through.
  - These numbers are on SYNTHETIC data. Rerun on the real InSDN CSVs before quoting them:
        python trust_model.py <folder with the 3 InSDN CSVs>


RESULTS ON THE REAL InSDN DATASET (343,889 flows; 5,000-flow sample, random_state=42)
=====================================================================================
Data: CSVs unzipped into ..\insdn_data\ . Run:
  python trust_model.py ..\insdn_data 5000 results_insdn_5k
  python kg_builder_learned.py ..\insdn_data          (output saved in run_insdn\)

                                                   accuracy precision recall  F1    ROC-AUC
  Rule-based + label base (mid-review, LEAKY)       0.980    0.975     1.000  0.987  1.000
  Rule-based, no label (static baseline)            0.603    0.954     0.526  0.679  0.729
  Flat MLP, random 5-fold                           0.996    0.997     0.998  0.997  0.999
  Graph MLP / GNN, random 5-fold                    0.999    1.000     0.999  0.999  1.000
  Flat MLP, chronological (train past/test future)  0.844    0.697     1.000  0.821  0.998
  Graph MLP / GNN, chronological                    0.962    0.904     1.000  0.950  0.950   (device-keyed graph; was 0.915 keyed by IP)

What to say about these numbers
  - Without the label, the hand-written rules catch only 53% of attacks.
  - Random-split scores (~99.9%) are optimistic. InSDN has very few hosts: 192.168.20.133 sends
    ~80% of Normal traffic and 200.175.2.130 ~1/3 of attacks, so the model partly memorises hosts.
  - On UNSEEN devices (results_insdn_5k\unseen_devices_*.csv) it does not generalise: holding out
    192.168.20.133 makes both models flag 99.9% of its normal flows; holding out 200.175.2.130 the
    graph model catches 0% of its attacks (flat MLP 43%). This is the cold-start risk from slide 34,
    now measured.
  - Chronological split is the fairest deployment test: the graph model beats the flat one
    (accuracy 0.962 vs 0.844, F1 0.950 vs 0.821), catching every future attack with fewer false alarms.
  - Pipeline (run_insdn\output.txt, Section 7): learned Layer 3 stops 100% of attacks with 0.3% false
    alarms. The learned trust scores are almost all near 0 or 1 (only 4 flows land in FLAG), so the
    Layer 4 "semantic rescue" changes no outcomes on InSDN. Layer 3 DENY 3,981 vs Layer 5 BLOCKED 3,070:
    the difference was REROUTED to inspection, not let through. The old "rescued N flows" line counted
    reroutes as rescues.


DYNAMIC IPs (DHCP) AND COLD START
=================================
Problem: graph nodes were IPs, and device trust was a plain average over every flow an IP ever sent.
With DHCP, a new user who gets a malicious user's old IP inherited that history.

Fix (identity.py, used by trust_model.py and kg_builder_learned.py):
  - A graph node is a DEVICE = IP + lease session ("192.168.3.130#2"), not a bare IP.
      * With a DHCP lease log (ip, client, start, end): each flow maps to the client holding the IP.
      * Without one: an IP silent for longer than one lease (LEASE_GAP = 24 h) starts a new session.
    The new session starts with no history, and flow rules carry Src_Device, so they belong to that
    lease and must be flushed when it ends.
  - Device trust = time-decayed average (HALF_LIFE 6 h) pulled towards a neutral prior of 0.5
    (worth PRIOR_WEIGHT = 3 flows). A device with no flows is 0.5, one bad flow does not condemn it,
    and old behaviour fades.
  - Policy 9, cold-start probation: a device with < 5 earlier flows in its session whose trust is
    UNCERTAIN (0.2 to 0.7) and would be blocked is sent to inspection instead.
    Confidently malicious flows (< 0.2) and dangerous behaviour (Policy 7) are still blocked.
    The 0.2 floor matters: without it, InSDN's spoofed-source DDoS (every packet a "new device")
    pushed 1,783 attacks from BLOCKED to inspection.

Test: python test_dynamic_ip.py ..\insdn_data
  Replays 150 real Normal flows under attacker 192.168.3.130's IP, 2 days after its last flow:
                                          graph keyed by IP (old)   keyed by device (new)
    new user's device trust (plain mean)        0.222  (HIGH risk)      0.98
    new user's flows trusted                    100%                    100%
    attacker's own flows still caught           100%                    100%
  On InSDN the per-flow scores were not contaminated, because the model leans on flow features.
  The inherited HIGH device risk was the real damage, and it is gone.

Limits
  - InSDN has no MAC addresses or DHCP logs, so sessions come from the 24 h silence heuristic. A
    reassignment within 24 h of the old user's last packet is not detected. Feed real DHCP leases
    (or MACs from the SDN controller) via assign_device_ids(df, leases=...) when available.
  - Cold start limits the damage from missing history but cannot fix generalisation. An unseen
    device whose normal traffic looks unlike anything in training is still flagged
    (results_insdn_5k\unseen_devices_graph.csv: holding out 192.168.20.133 flags 99.9% of its normal
    flows). Probation never fires on InSDN because the learned scores are almost all near 0 or 1.


A REAL GNN (GraphSAGE, PyTorch Geometric) - gnn_insdn.py, model in ..\live_demo\gnn.py
=======================================================================================
The "Graph MLP / GNN" above was not a trained GNN: it averaged neighbour features once, up front
(SGC/SIGN-style), then trained an ordinary MLP. It is now replaced by a real one:
  - nodes = devices (IP + lease session), edges = flows carrying only the flow's own features
  - a learned edge encoder; each node starts from the mean of its encoded in/out flows + degrees
  - 2 GraphSAGE message-passing layers (learned aggregation, both edge directions)
  - each flow scored from [source node, destination node, flow] -> P(attack); trust = 1 - P
  - no hand-made neighbourhood features: the network learns fan-out/fan-in patterns itself
Run inside WSL:  ~/kgzt-venv/bin/python gnn_insdn.py ../insdn_data

InSDN, 5,000 flows (results_insdn_5k\gnn_comparison.csv):
                                        accuracy precision recall  F1     ROC-AUC
  MLP, flow features only                0.996    0.997     0.998  0.997  0.999
  MLP + hand-made graph features         0.999    0.999     1.000  1.000  1.000
  GNN (GraphSAGE)                        1.000    1.000     0.999  1.000  1.000
  MLP, flow only - past->future          0.844    0.697     1.000  0.821  0.998
  MLP + graph feats - past->future       0.962    0.904     1.000  0.950  0.950
  GNN - past->future                     0.997    0.991     1.000  0.995  0.997

  - On the realistic test (train on the past, score the future) the GNN is clearly best:
    F1 0.995 vs 0.950 (hand-made graph features) vs 0.821 (no graph).
  - Unseen devices (results_insdn_5k\unseen_devices_gnn.csv) are mixed: the GNN catches all of
    held-out 192.168.3.130's attacks (MLP 38%) and has no false alarms on 185.127.17.56 (MLP 37%),
    but catches only 54% of 200.175.2.130's attacks (MLP 75%), and still flags 100% of held-out
    192.168.20.133's normal traffic - the InSDN "too few hosts" limit no model fixes.
  - One training seed per split; differences of a few tenths of a percent are noise.
  - Past->future scoring uses the full graph at test time (features of all flows, labels only of
    training flows), the same footing the hand-made graph features had.


SELF-SUPERVISED PRE-TRAINING (ssl_insdn.py, run in WSL: ~/kgzt-venv/bin/python ssl_insdn.py ../insdn_data)
==========================================================================================================
Why: labelled flows are scarce on a real network; unlabelled traffic is not. Each model is pre-trained
WITHOUT labels on 40,000 unlabelled InSDN flows from before the test period, then fine-tuned with
2/5/10/100% of the training labels, and compared with the same model trained from scratch.
  - MLP: masked feature modelling (hide 30% of a flow's 33 features, reconstruct them)
  - GNN: masked edge modelling (hide 30% of the flows in the graph, rebuild each from its endpoints)
  - Fine-tuning of pre-trained models: linear probe, then a gentle full fine-tune (LP-FT).
    A first single-stage version over-wrote the pre-training; its results are kept as *_v1 files.
  - No leakage: no labels in pre-training; only traffic before the test period; for the unseen-device
    test the held-out hosts are excluded from the pre-training pool too.

Past -> future, 5 seeds (results_insdn_5k\ssl_label_efficiency.csv), F1 mean / false-alarm rate:
  labels   MLP scratch     MLP self-sup.    GNN scratch     GNN self-sup.
  2%       0.747 / 38.6%   0.769 / 35.4%    0.870 / 19.9%   0.760 / 36.8%
  5%       0.740 / 40.1%   0.767 / 35.7%    0.818 / 31.8%   0.760 / 36.8%
  10%      0.780 / 32.7%   0.834 / 24.0%    0.888 / 15.6%   0.867 / 18.6%
  100%     0.947 /  6.3%   0.965 /  4.0%    0.997 /  0.3%   0.954 /  5.4%

  - Self-supervision helps the MLP at every label level (+2 to +5 F1 points; at 100% labels false alarms
    6.3% -> 4.0% and run-to-run spread 0.019 -> 0.002).
  - It does NOT help the GNN: worse at every level; the label-trained GNN stays the best model. The
    masked-edge task did not teach the GNN anything the labels did not, and with 2% and 5% labels the
    pre-trained GNN ends identical, so fine-tuning barely moves it.
  - Low-label results vary a lot between seeds (std up to 0.2), so gains under ~0.03 F1 are not reliable.

Unseen devices, 100% labels (results_insdn_5k\ssl_unseen_devices.csv): mixed.
  - Self-supervised MLP cuts false alarms on the held-out main normal host 192.168.20.133 from 46.6% to
    12.2%, but raises them on 185.127.17.56 (0.7% -> 23.4%) and catches less of 192.168.3.130's attacks
    (99.2% -> 58.6%).
  - Self-supervised GNN is no better on unseen devices and worse on 200.175.2.130 (96.1% -> 55.1% caught).


HOW FAR CAN THE HAND-WRITTEN RULES GO? (rules_tuning.py ../insdn_data)
======================================================================
Same 5,000 flows, 5-fold cross-validation (anything tuned is tuned on 4 folds, scored on the 5th):
                                          accuracy precision recall  F1
  Rules as written (trust < 0.7 = attack)  0.603    0.954     0.526  0.679
  Same rules, threshold tuned              0.797    0.797     1.000  0.887   <- flags EVERY flow
  Same rule signals, weights learned       0.874    0.887     0.965  0.924   (logistic regression)
  Learned MLP (33 flow features)           0.996    0.997     0.998  0.997
  - The tuned threshold just learns "everything is an attack" (79.7% of flows are), so its accuracy
    equals the attack share and its AUC is 0.500: no real improvement.
  - Learning one weight per rule lifts the rules to 0.874 while keeping them readable. 5 of the 16
    rules never fire on InSDN, and "bytes/s > 1e6" points the wrong way (it marks normal traffic).
  - Boundary note: 535 flows score exactly 0.700, which the rules ALLOW (trust >= 0.7). Without
    rounding, float error tips some below 0.7 and gives 0.697 instead of the correct 0.603.

Learned thresholds (decision trees on the same 18 raw measurements) and the past -> future check:
                                         random 5-fold   past -> future   (accuracy)
  Rules as written                        0.603           0.934 (no training; future = 36% attacks, mostly floods)
  Rule weights learned                    0.874           0.359 (flags everything)
  Rules, learned thresholds, tree depth 3 0.991           0.925
  Learned MLP (flow features)             0.996           0.844
  MLP + hand-made graph features          0.999           0.962
  GNN                                     1.000           0.997
  Models fitted to past traffic look strong on random splits but slip on future traffic; only the GNN
  is strong on both. The depth-3 rules are in results_insdn_5k\learned_rules_depth3.txt.


CORRECTION: THE PLAIN PAST -> FUTURE TEST IS NARROW (gnn_sanity_check.py, fair_tests.py)
========================================================================================
The earlier "generalises best over time" claim overstated what this split shows. Its test period holds
only Normal (962) and DDoS (538) and its training period is 98.4% attacks (about 56 normal flows).

Are the GNN's scores real? Yes (gnn_sanity_check.py, results_insdn_5k\gnn_sanity_check.csv):
  - 5 seeds: F1 0.995-1.000, at most 5 errors in 1,500 flows
  - no peeking at later traffic (past + current batch only): F1 still 0.997
  - shuffled training labels: accuracy 0.255, so the score is not a label leak. Its AUC is 0.147, not
    the 0.5 I expected, which shows how separable this test's two classes are.

Test A, every attack type, later traffic (earliest 70% of EACH label trains, latest 30% tests;
results_insdn_5k\fair_test_every_class.csv). Calling everything an attack would score 0.796.
                            accuracy  precision  recall   F1     false alarms
  Rules as written           0.681     0.936      0.643   0.762  17.0%
  Decision tree, depth 3     0.944     0.991      0.938   0.964   3.3%
  MLP, flow features         0.991     0.997      0.992   0.995   1.3%
  MLP + graph features       0.995     0.998      0.995   0.997   0.7%
  GNN (mean of 5 seeds)      1.000     1.000      1.000   1.000   0.0%
  The classes share hosts and time spans across this split, so these scores are still optimistic.

Test B, attack type never seen in training (results_insdn_5k\fair_test_new_attack.csv), share caught:
                            DDoS    DoS     Probe    worst false alarms
  Rules as written           97.8%   15.5%   16.6%   17.0%
  Decision tree, depth 3    100%     45.2%  100%      6.2%
  MLP, flow features         99.9%   91.3%   62.6%    1.0%
  MLP + graph features       99.9%    1.6%  100%      0.7%
  GNN (mean of 5 seeds)      92.0%  100%     79.8%    0%
  Only the GNN never collapses on a new type. Limit: attacker hosts can appear in training under other
  attack types, so this tests new attacks, not new attackers (see the unseen-device test for that).

The self-supervised results above used the narrow split, so treat them as provisional.


IS THE GNN'S 1.000 OVERFITTING? (overfit_check.py, new_hosts_compare.py)
========================================================================
Not in the classic sense, but 1.000 is not generalisation. It describes hosts seen in training.
results_insdn_5k\overfit_check.csv, overfit_check_run.txt, new_hosts_compare.csv. On test A (all attack
types, later traffic, all-attack answer 0.796):
  Train vs test curves, 60 epochs      both reach 1.000; test loss never rises    -> no classic overfitting
  Earliest 40% trains (time gap)       0.999                                      -> holds over time
  Shuffled training labels             0.556                                      -> not a label leak
  Flow measurements erased             0.986 (graph structure only)               -> position in the graph
                                                                                     nearly gives the answer
  Graph rewired at random              0.991 (flow measurements only)             -> either signal is enough
  Degree features erased               1.000
  One rule on one feature              0.886 (packet length std <= 13.5 = attack)  -> the test is easy
  1% / 5% / 25% of training labels     0.838 / 0.927 / 0.938 (false alarms 80% / 35% / 24%)

Source hosts never seen in training, same 5 folds for every model (all-attack answer: accuracy 0.797, F1 0.887):
                            accuracy   F1      largest held-out host in each fold, accuracy:
                                               200.175.2.130  192.168.20.133  192.168.3.130  192.168.20.134  185.127.17.56
  Rules as written           0.603     0.679    0.218          0.980           0.380          0.884           0.894
  Decision tree, depth 3     0.684     0.798    0.641          0.186           0.689          0.950           0.992
  MLP, flow features         0.588     0.730    0.435          0.041           0.689          0.963           0.948
  MLP + graph features       0.642     0.773    0.745          0.041           0.392          0.999           0.940
  GNN                        0.691     0.808    0.544          0.041           1.000          1.000           0.999
No model beats calling everything an attack on never-seen hosts. InSDN has too few hosts to train or test
transfer properly: it needs a second, different network. Pooled AUC is left out here because it mixes
scores from different fold models and can mislead.


CAN NEW-HOST ACCURACY REACH 0.90? (new_hosts_improve.py) No.
============================================================
Same 5,000 test flows and folds; training on up to 60,000 flows from the full dataset minus held-out hosts
(results_insdn_5k\new_hosts_improve.csv). The all-attack answer scores accuracy 0.797, balanced 0.500.
                                                  accuracy  balanced   F1    false alarms
  GNN on the 5,000-flow sample (earlier)           0.691     -         0.808   80.0%
  GNN, full dataset                                0.621     0.463     0.754   80.3%
  Gradient boosting, all features, threshold 0.5   0.705     0.517     0.819   80.0%
  Gradient boosting, no fingerprints, 0.5          0.650     0.483     0.777   79.8%
  Random forest, all features, threshold 0.5       0.729     0.678     0.818   40.7%   <- best
  Random forest, no fingerprints, 0.5              0.662     0.636     0.762   40.7%
  Thresholds tuned on training hosts made every variant worse or no better (0.536-0.647).
  Strict gradient boosting, tuned (no flows to held-out hosts either): 0.654 all features, 0.521 no fingerprints.
Best per fold (random forest): 0.434, 0.512, 0.996, 0.965, 0.999. The first two folds hold 49% of the flows
(led by 200.175.2.130 and 192.168.20.133). Reaching 0.90 overall would need about 0.81 on them; they are at 0.46.
0.729 is the best of 10 variants read from the test folds, so it is slightly optimistic, and no accuracy
here beats the all-attack answer. The real gain is balance: false alarms halve (80% to 41%).


A SECOND NETWORK: CIC-IDS2017 (cross_network.py, cross_network_rich.py, cross_network_confirm.py)
=================================================================================================
Data: CIC-IDS2017.zip, unzipped to ..\cicids2017_data\ (885 MB, 2,830,743 flows, 19.7% attack after cleaning).
This is the MachineLearningCSV-style copy: NO IPs, timestamps or protocol. So no graph, no GNN, and its own
hosts cannot be held out. It can only add flow-level training variety. I did not correct its known labelling errors.

Across networks, 27 shared features (results_insdn_5k\cross_network.csv):
                                  accuracy  balanced  false alarms
  Random forest, within InSDN      0.999     0.999      0.2%      (random split)
  Random forest, within CIC        0.997     0.996      0.3%      (random split)
  Train InSDN, test CIC            0.799     0.833     22.4%      (all-normal answer: 0.804)
  Train CIC, test InSDN            0.203     0.500      0.0%      (catches 0% of attacks)
Near-perfect within a network, poor across networks: the transfer problem is real, in both directions.

InSDN new-host test, trained with CIC added, every variant (cross_network.csv, cross_network_rich.csv):
                                         InSDN only  + CIC, 27 feat.  + CIC, 76 feat. 30k  + CIC, 76 feat. 120k
  Random forest                            0.749       0.817            0.801               0.780
  Gradient boosting                        0.703       0.821            0.835               0.834
  MLP                                      0.663       0.820            0.750               0.802
  Averaged scores                           -           -               0.805               0.809

Clean confirmation of the chosen variant (gradient boosting, 76 features, CIC 120k per class) on 3 fresh
samples and host groupings, nothing tuned (cross_network_confirm.csv):
                  accuracy (range)      balanced  F1     attacks caught  false alarms
  InSDN only      0.741                 0.608     0.837  83.0%           61.4%
  InSDN + CIC     0.845 (0.836-0.853)   0.891     0.893  81.3%            3.2%
  All-attack      about 0.80            0.500     0.89   100%           100%

  - Real improvement, first result to beat the all-attack answer, but NOT the 90s.
  - Main normal host 0.25-0.31 -> 0.94-1.00. The fold led by attacker 200.175.2.130 stays near 0.57, and
    it holds about a third of the flows; that fold is what keeps accuracy below 0.90.
  - Limits: fresh samples still come from the same InSDN hosts; this is a flow-level gradient-boosting model,
    not the GNN; the live controller cannot use it as is, since switch counters do not give these 76 measurements.


CATCHING MORE ATTACKS ON NEVER-SEEN HOSTS (recall_tuning.py)
============================================================
Gradient boosting, 76 features, InSDN + 120k per class from CIC-IDS2017. Rule fixed in advance: most attacks
caught with false alarms <= 10%. Attack weight and threshold chosen on 3 development samples; confirmed on 3
new samples (results_insdn_5k\recall_tuning_curve.csv, recall_tuning_confirm.csv).
                                     accuracy  attacks caught  false alarms
  Development, threshold 0.10         0.876     86.9%           9.4%
  New samples, threshold 0.50 before  0.819     79.0%           6.2%
  New samples, threshold 0.10         0.867     86.5%          12.4%   (per sample 4.9%, 8.3%, 24.0%)
  - Attacks caught rise by 7.5 points, but false alarms double and miss the 10% target on new samples.
  - Results depend on how hosts fall into folds: accuracy 0.77-0.85 at threshold 0.5 across these samples,
    so the earlier 0.845 / 81.3% were on the high side of that range.
  - Attack weight 5 gave no better point inside the rule.
Caught by label at threshold 0.10 (development): DDoS 100%, Probe 99.7%, DoS 35.6%, BFA 22.6%, BOTNET 25.0% (8 flows).
Attacker 200.175.2.130: Probe 99.6%, DoS 32.4%, BFA 7.7%. Unseen DoS and brute force are the remaining gap.
