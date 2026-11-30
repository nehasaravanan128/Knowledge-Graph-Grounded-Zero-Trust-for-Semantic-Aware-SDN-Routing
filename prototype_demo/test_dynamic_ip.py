"""Tests for dynamic IPs (DHCP reassignment) and cold start, on the real InSDN data.

Scenario: the internal attacker 192.168.3.130 goes quiet. Two days later DHCP gives that same
address to an innocent office user (we replay real Normal flows from 192.168.20.133 under the
attacker's old IP). The new user must NOT inherit the attacker's history and be blocked, while
the attacker's own flows must still be caught.

    python test_dynamic_ip.py ..\\insdn_data
"""
import sys
import warnings

import numpy as np
import pandas as pd

from identity import (PRIOR_TRUST, _match_leases, add_history, assign_device_ids,
                      device_trust)
from trust_model import SEED, is_attack, learned_trust_scores, load_insdn

warnings.filterwarnings("ignore")
ATTACKER, DONOR, N_NEW_USER = "192.168.3.130", "192.168.20.133", 150


def build_scenario(data_dir):
    df = load_insdn(data_dir)
    sample = df.sample(n=5000, random_state=SEED)
    rest = df.drop(sample.index)

    # The new user: real Normal flows (not in the sample) replayed under the attacker's old IP,
    # starting two days after the attacker's last flow (a lease gap later)
    donor = rest[(rest["Src IP"] == DONOR) & (rest["Label"] == "Normal")]
    new_user = donor.sample(n=N_NEW_USER, random_state=SEED).sort_values("Timestamp").copy()
    start = df.loc[df["Src IP"] == ATTACKER, "Timestamp"].max() + pd.Timedelta("2D")
    new_user["Timestamp"] = start + (new_user["Timestamp"] - new_user["Timestamp"].min()) / 100
    new_user["Src IP"] = ATTACKER
    new_user.index = range(len(df), len(df) + len(new_user))

    full = pd.concat([df, new_user])
    full = add_history(assign_device_ids(full))         # sessions found on the full timeline
    scen = full.loc[sample.index.append(new_user.index)].reset_index(drop=True)
    scen["is_new_user"] = np.r_[np.zeros(len(sample), bool), np.ones(len(new_user), bool)]
    return scen


def evaluate(scen, key):
    """Score every flow with the graph keyed on IPs (old) or on devices (new)."""
    d = scen if key == "Device" else scen.drop(columns=["Src Device", "Dst Device"])
    d = d.copy()
    d["Trust_Score"] = learned_trust_scores(d)
    node = "Src Device" if key == "Device" else "Src IP"
    new = d[scen["is_new_user"]]
    old_attacker = d[(scen["Src IP"] == ATTACKER) & ~scen["is_new_user"] & (is_attack(scen["Label"]) == 1)]
    node_flows = d[d[node] == new[node].iloc[0]]
    return {
        "new user's flows trusted (>=0.7)": (new["Trust_Score"] >= 0.7).mean(),
        "new user's flows denied (<0.4)": (new["Trust_Score"] < 0.4).mean(),
        # the mid-review formula: plain mean over every flow the node ever sent
        "new user's device trust, plain mean": node_flows["Trust_Score"].mean(),
        "new user's device trust, decay + prior": device_trust(node_flows[["Timestamp", "Trust_Score"]]),
        "attacker's own flows caught (<0.7)": (old_attacker["Trust_Score"] < 0.7).mean(),
    }


def test_cold_start_prior():
    empty = pd.DataFrame({"Timestamp": pd.to_datetime([]), "Trust_Score": []})
    assert device_trust(empty) == PRIOR_TRUST
    t0 = pd.Timestamp("2020-01-01")
    one_bad = pd.DataFrame({"Timestamp": [t0], "Trust_Score": [0.0]})
    assert 0.3 < device_trust(one_bad) < 0.5, "one bad flow must not condemn a new device"
    # recent good behaviour outweighs old bad behaviour (time decay)
    hist = pd.DataFrame({"Timestamp": [t0] * 10 + [t0 + pd.Timedelta("2D")] * 10,
                         "Trust_Score": [0.0] * 10 + [1.0] * 10})
    assert device_trust(hist) > 0.7
    print("cold-start prior and time decay: OK")


def test_lease_log():
    flows = pd.DataFrame({"Src IP": ["10.0.0.5"] * 2, "Dst IP": ["10.0.0.1"] * 2,
                          "Timestamp": pd.to_datetime(["2020-01-01 09:00", "2020-01-01 15:00"])})
    leases = pd.DataFrame({"ip": ["10.0.0.5"] * 2, "client": ["aa:aa", "bb:bb"],
                           "start": pd.to_datetime(["2020-01-01 08:00", "2020-01-01 14:00"]),
                           "end": pd.to_datetime(["2020-01-01 12:00", "2020-01-01 20:00"])})
    ids = assign_device_ids(flows, leases=leases)["Src Device"].tolist()
    assert ids == ["10.0.0.5#aa:aa", "10.0.0.5#bb:bb"], ids
    # without a lease log, a long silence also starts a new session
    ids = assign_device_ids(flows.assign(Timestamp=pd.to_datetime(["2020-01-01", "2020-01-03"])))
    assert ids["Src Device"].tolist() == ["10.0.0.5#0", "10.0.0.5#1"]
    print("DHCP lease log and silence-gap detection: OK")


if __name__ == "__main__":
    test_cold_start_prior()
    test_lease_log()
    scen = build_scenario(sys.argv[1] if len(sys.argv) > 1 else "../insdn_data")
    print(f"\nnew user's flows get device {scen.loc[scen['is_new_user'], 'Src Device'].iloc[0]}; "
          f"attacker's flows were on {sorted(scen.loc[(scen['Src IP'] == ATTACKER) & ~scen['is_new_user'], 'Src Device'].unique())}")
    res = pd.DataFrame({"graph keyed by IP (old)": evaluate(scen, "IP"),
                        "graph keyed by device (new)": evaluate(scen, "Device")}).round(3)
    print("\nIP reassignment scenario (150 innocent flows on the attacker's old IP):")
    print(res.to_string())
    new = res["graph keyed by device (new)"]
    assert new["new user's flows trusted (>=0.7)"] >= 0.9, "new holder of a reused IP is being punished"
    assert new["new user's device trust, plain mean"] >= 0.7, "new holder inherited the old device's risk"
    assert new["attacker's own flows caught (<0.7)"] >= 0.95, "attacker no longer caught"
    print("\nIP reassignment: OK")
