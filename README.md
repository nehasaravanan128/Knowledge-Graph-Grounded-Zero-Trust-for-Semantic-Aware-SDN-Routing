# Knowledge Graph Grounded Zero Trust for Semantic Aware SDN Routing

A Zero Trust SDN controller in which one live network knowledge graph holds device identity,
learned trust, operator intent and enforcement. Trust is learned by an MLP and a GraphSAGE graph
neural network, devices are identified by IP and MAC address so that a reused DHCP address starts
clean, and operator policy is written in a small intent language that compiles into graph
constraints and OpenFlow rules.

Neha Saravanan, Mortha Sathwik and Y. Pranavi Reddy, Group A17, Dept. of Artificial Intelligence &
Data Science, Amrita Vishwa Vidyapeetham, Coimbatore.

## Contents

| Folder | What it holds |
|---|---|
| `prototype_demo/` | Offline experiments on InSDN: learned trust (MLP and GNN), label leak check, unseen devices, DHCP address reuse. See `README.txt`. |
| `live_demo/` | The live system: a 39 host Mininet network with 8 Open vSwitch switches, the os-ken controller, intent layer, dashboard, tests and ablation scripts. See `README_LIVE.md`. |
| `conference_paper/` | The IEEE conference paper (LaTeX source, figures, PDF). |
| `final_report/` | The full project report. |
| `final_slides/` | The final review slides (Beamer). |

## Main results

* Without the label, the earlier rule based trust caught only 52.6% of InSDN attacks.
* Trained on past traffic and tested on future traffic, the GNN reaches F1 0.995 on InSDN, against
  0.950 for an MLP with graph features and 0.821 without them.
* Live, every configuration with learned trust stopped all attacks in three runs; rules only let
  SSH brute force through and blocked 20 to 24 legitimate flows per run.
* All nine live intent checks passed.

## Running it

Offline experiments (Windows or Linux):

```
pip install pandas numpy scikit-learn networkx matplotlib torch torch_geometric
cd prototype_demo
python trust_model.py ../insdn_data
python gnn_insdn.py ../insdn_data
```

Live demo (WSL2 Ubuntu 22.04):

```
cd live_demo
sudo bash setup_wsl.sh
bash run_test.sh demo enforce
python3 -m http.server 8000 -d www     # dashboard at http://localhost:8000
```

## Data

The datasets are not included. Download InSDN (Elsayed et al., IEEE Access, 2020) and place
`Normal_data.csv`, `OVS.csv` and `metasploitable-2.csv` in `insdn_data/`.
