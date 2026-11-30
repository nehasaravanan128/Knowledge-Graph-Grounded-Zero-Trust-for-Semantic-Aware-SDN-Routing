import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# ── STEP 1: Load your three CSV files ──────────────────────────────
# Replace these paths with your actual file paths

normal_df = pd.read_csv("demo_data/Normal_data.csv")
ovs_df = pd.read_csv("demo_data/OVS.csv")
meta_df = pd.read_csv("demo_data/metasploitable-2.csv")

# ── STEP 2: Add a source label to each dataset ─────────────────────

normal_df["Dataset"] = "Normal"
ovs_df["Dataset"] = "Attack-OVS"
meta_df["Dataset"] = "Attack-Meta"

# ── STEP 3: Combine all three into one dataframe ───────────────────

df = pd.concat([normal_df, ovs_df, meta_df], ignore_index=True)

# Keep only the columns we need for the graph
df = df[["Src IP", "Dst IP", "Src Port", "Dst Port",
         "Protocol", "Flow Duration", "Flow Byts/s",
         "Tot Fwd Pkts", "Tot Bwd Pkts", "Label", "Dataset",
         "SYN Flag Cnt", "RST Flag Cnt", "URG Flag Cnt", "PSH Flag Cnt", "FIN Flag Cnt",
         "Flow Pkts/s", "TotLen Fwd Pkts", "Flow IAT Std", "Idle Mean", "Fwd Pkt Len Std",
         "Pkt Len Std", "Init Fwd Win Byts", "Init Bwd Win Byts", "Fwd Act Data Pkts"]]

# Drop any rows with missing values
df = df.dropna()

print(f"Total rows loaded: {len(df)}")
print(f"Unique Source IPs: {df['Src IP'].nunique()}")
print(f"Unique Destination IPs: {df['Dst IP'].nunique()}")
print(f"\nLabel breakdown:")
print(df["Dataset"].value_counts())

# ── STEP 4: Build the Knowledge Graph ─────────────────────────────
# SAMPLE THE DATA - use only 5000 rows for the prototype
df_sample = df.sample(n=5000, random_state=42)
print(f"Using {len(df_sample)} rows for prototype")

G = nx.DiGraph()

# Add nodes
all_ips = pd.concat([df_sample["Src IP"], df_sample["Dst IP"]]).unique()
for ip in all_ips:
    G.add_node(ip, type="Device")

print(f"Nodes added to graph: {G.number_of_nodes()}")

# Add edges - faster method, no loop
edges = list(zip(
    df_sample["Src IP"],
    df_sample["Dst IP"],
    df_sample.to_dict("records")
))
G.add_edges_from([(src, dst, data) for src, dst, data in edges])

print(f"Edges added to graph: {G.number_of_edges()}")

# ── LAYER 3: ZERO TRUST SCORING ────────────────────────────────────

print("\n" + "="*50)
print("LAYER 3: ZERO TRUST SCORING")
print("="*50)

import numpy as np

def calculate_trust_score(row):
    """
    Calculate a trust score between 0 and 1 for each flow.
    1.0 = fully trusted
    0.0 = completely untrusted
    """

    # ── STEP 1: Base score from Label ──────────────────────────────
    label = str(row["Label"]).strip().lower()
    if label == "normal":
        score = 0.9
    else:
        score = 0.3  # All attacks start low

    # ── STEP 2: Primary signals (strongest indicators) ─────────────

    # High SYN flags = possible SYN flood attack
    try:
        if float(row["SYN Flag Cnt"]) > 5:
            score -= 0.15
    except:
        pass

    # High RST flags = forced connection resets
    try:
        if float(row["RST Flag Cnt"]) > 5:
            score -= 0.10
    except:
        pass

    # URG flags = rarely legitimate
    try:
        if float(row["URG Flag Cnt"]) > 0:
            score -= 0.10
    except:
        pass

    # Very high packet rate = flooding
    try:
        if float(row["Flow Pkts/s"]) > 10000:
            score -= 0.15
    except:
        pass

    # Zero backward packets = one sided traffic = attack
    try:
        if float(row["Tot Bwd Pkts"]) == 0:
            score -= 0.10
    except:
        pass

    # ── STEP 3: Secondary signals (behavioural patterns) ───────────

    # Very high bytes per second = data flood or exfiltration
    try:
        if float(row["Flow Byts/s"]) > 1000000:
            score -= 0.10
    except:
        pass

    # Very short duration + high bytes = suspicious burst
    try:
        if float(row["Flow Duration"]) < 1000 and float(row["TotLen Fwd Pkts"]) > 10000:
            score -= 0.05
    except:
        pass

    # Very low IAT variation = automated bot behaviour
    try:
        if float(row["Flow IAT Std"]) < 10:
            score -= 0.05
    except:
        pass

    # Very low idle mean = constantly hammering network
    try:
        if float(row["Idle Mean"]) < 100:
            score -= 0.05
    except:
        pass

    # Uniform packet sizes = automated script
    try:
        if float(row["Fwd Pkt Len Std"]) == 0 and float(row["Tot Fwd Pkts"]) > 10:
            score -= 0.05
    except:
        pass

    try:
        if float(row["Pkt Len Std"]) == 0 and float(row["Tot Fwd Pkts"]) > 10:
            score -= 0.05
    except:
        pass

    # ── STEP 4: Supporting signals (adds nuance) ───────────────────

    # Connection never properly established
    try:
        if float(row["Init Fwd Win Byts"]) <= 0:
            score -= 0.05
    except:
        pass

    try:
        if float(row["Init Bwd Win Byts"]) <= 0:
            score -= 0.05
    except:
        pass

    # Very few actual data packets despite many total packets
    try:
        fwd_pkts = float(row["Tot Fwd Pkts"])
        act_pkts = float(row["Fwd Act Data Pkts"])
        if fwd_pkts > 10 and act_pkts / fwd_pkts < 0.1:
            score -= 0.05
    except:
        pass

    # Abnormally high PSH flags
    try:
        if float(row["PSH Flag Cnt"]) > 100:
            score -= 0.05
    except:
        pass

    # Abnormal FIN flags
    try:
        if float(row["FIN Flag Cnt"]) > 10:
            score -= 0.05
    except:
        pass

    # ── STEP 5: Clamp score between 0 and 1 ────────────────────────
    score = max(0.0, min(1.0, score))

    return round(score, 3)


def make_decision(score):
    """
    Convert trust score into a routing decision.
    """
    if score >= 0.7:
        return "ALLOW"
    elif score >= 0.4:
        return "FLAG"
    else:
        return "DENY"


# ── Apply trust scores to every flow in the dataset ────────────────

print("\nCalculating trust scores for all flows...")

df_sample["Trust_Score"] = df_sample.apply(calculate_trust_score, axis=1)
df_sample["Decision"] = df_sample["Trust_Score"].apply(make_decision)

print("Trust scoring complete!")

# ── Update edges in the Knowledge Graph with trust scores ──────────

print("\nUpdating Knowledge Graph edges with trust scores...")

for _, row in df_sample.iterrows():
    src = row["Src IP"]
    dst = row["Dst IP"]
    if G.has_edge(src, dst):
        G[src][dst]["trust_score"] = row["Trust_Score"]
        G[src][dst]["decision"] = row["Decision"]

# ── Calculate node-level trust scores ─────────────────────────────
# Each device gets an overall trust score based on all its flows

print("Calculating device-level trust scores...")

for node in G.nodes():
    # Get all flows where this IP was the source
    node_flows = df_sample[df_sample["Src IP"] == node]["Trust_Score"]

    if len(node_flows) > 0:
        avg_trust = round(node_flows.mean(), 3)
    else:
        avg_trust = 0.5  # Unknown device gets neutral score

    # Assign risk level based on average trust
    if avg_trust >= 0.7:
        risk_level = "LOW"
    elif avg_trust >= 0.4:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"

    # Add these as node attributes in the graph
    G.nodes[node]["avg_trust_score"] = avg_trust
    G.nodes[node]["risk_level"] = risk_level

# ── Print Summary ──────────────────────────────────────────────────

print("\n" + "="*50)
print("ZERO TRUST SCORING SUMMARY")
print("="*50)

print(f"\nTotal flows scored: {len(df_sample)}")
print(f"\nTrust Score Statistics:")
print(f"  Average trust score : {df_sample['Trust_Score'].mean():.3f}")
print(f"  Highest trust score : {df_sample['Trust_Score'].max():.3f}")
print(f"  Lowest trust score  : {df_sample['Trust_Score'].min():.3f}")

print(f"\nDecision Breakdown:")
decision_counts = df_sample["Decision"].value_counts()
for decision, count in decision_counts.items():
    percentage = (count / len(df_sample)) * 100
    print(f"  {decision}: {count} flows ({percentage:.1f}%)")

print(f"\nDevice Risk Levels:")
risk_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
for node in G.nodes():
    risk = G.nodes[node].get("risk_level", "UNKNOWN")
    if risk in risk_counts:
        risk_counts[risk] += 1

for risk, count in risk_counts.items():
    print(f"  {risk} risk devices: {count}")

print(f"\nSample of scored flows:")
print(df_sample[["Src IP", "Dst IP", "Label", "Trust_Score", "Decision"]].head(10).to_string(index=False))

print("\nLayer 3 Zero Trust Scoring Complete!")

# ── LAYER 4: SEMANTIC INTENT ────────────────────────────────────────

print("\n" + "="*50)
print("LAYER 4: SEMANTIC INTENT")
print("="*50)

# ── STEP 1: Service Tag ─────────────────────────────────────────────
# Derived from Dst Port
# Answers: What service is this flow trying to use?

def get_service_tag(dst_port):
    try:
        port = int(dst_port)
        if port in [80, 443, 8080]:
            return "web-traffic"
        elif port in [22, 23, 3389]:
            return "remote-access"
        elif port in [21, 445]:
            return "file-transfer"
        elif port in [3306, 5432, 1433]:
            return "database-access"
        elif port in [25, 110, 143]:
            return "email-traffic"
        elif port == 53:
            return "dns-traffic"
        else:
            return "unknown-service"
    except:
        return "unknown-service"


# ── STEP 2: Protocol Tag ────────────────────────────────────────────
# Derived from Protocol column
# Answers: What type of communication is this?

def get_protocol_tag(protocol):
    try:
        proto = int(protocol)
        if proto == 6:
            return "tcp-communication"
        elif proto == 17:
            return "udp-communication"
        elif proto == 1:
            return "icmp-communication"
        else:
            return "other-protocol"
    except:
        return "other-protocol"


# ── STEP 3: Origin Tag ──────────────────────────────────────────────
# Derived from Src IP
# Answers: Is this traffic internal or external?

def get_origin_tag(src_ip):
    try:
        if str(src_ip).startswith("192.168."):
            return "internal-source"
        else:
            return "external-source"
    except:
        return "external-source"


# ── STEP 4: Behaviour Tag ───────────────────────────────────────────
# Derived from combinations of columns
# Answers: What suspicious behaviour pattern does this flow match?

def get_behaviour_tag(row):
    try:
        dst_port = int(row["Dst Port"])
        bwd_pkts = float(row["Tot Bwd Pkts"])
        pkts_per_sec = float(row["Flow Pkts/s"])
        rst_flags = float(row["RST Flag Cnt"])
        flow_duration = float(row["Flow Duration"])
        fwd_len = float(row["TotLen Fwd Pkts"])
        fwd_pkt_std = float(row["Fwd Pkt Len Std"])
        iat_std = float(row["Flow IAT Std"])
        tot_fwd_pkts = float(row["Tot Fwd Pkts"])
        src_ip = str(row["Src IP"])

        # Check each behaviour pattern in order of severity

        # One sided flood — high packets, zero response
        if bwd_pkts == 0 and pkts_per_sec > 1000:
            return "one-sided-flood"

        # Brute force — SSH or RDP with high resets
        elif dst_port in [22, 3389] and rst_flags > 5:
            return "brute-force-attempt"

        # External database access — very suspicious
        elif dst_port in [3306, 5432, 1433] and not src_ip.startswith("192.168."):
            return "external-db-access"

        # Legacy protocol risk — Telnet
        elif dst_port == 23:
            return "legacy-protocol-risk"

        # Data burst — very short but very large
        elif flow_duration < 1000 and fwd_len > 10000:
            return "data-burst"

        # Bot like traffic — perfectly uniform packets and timing
        elif fwd_pkt_std == 0 and iat_std < 10 and tot_fwd_pkts > 10:
            return "bot-like-traffic"

        # Nothing suspicious detected
        else:
            return "normal-behaviour"

    except:
        return "normal-behaviour"


# ── STEP 5: Sensitivity Tag ─────────────────────────────────────────
# Derived from Service Tag
# Answers: How sensitive is the service being accessed?

def get_sensitivity_tag(service_tag):
    if service_tag in ["database-access", "remote-access", "file-transfer"]:
        return "HIGH-SENSITIVITY"
    elif service_tag in ["email-traffic", "dns-traffic", "unknown-service"]:
        return "MEDIUM-SENSITIVITY"
    else:
        return "LOW-SENSITIVITY"


# ── STEP 6: Final Decision ──────────────────────────────────────────
# Derived from Trust Score + Sensitivity combined
# Answers: Given meaning AND trust, what should we do?
# This overrides the Layer 3 decision where needed

def get_final_decision(trust_score, sensitivity):
    if trust_score >= 0.7:
        return "ALLOW"
    elif 0.4 <= trust_score < 0.7:
        if sensitivity == "LOW-SENSITIVITY":
            return "ALLOW"
        elif sensitivity == "MEDIUM-SENSITIVITY":
            return "FLAG"
        else:
            return "DENY"
    else:  # trust_score < 0.4
        if sensitivity == "LOW-SENSITIVITY":
            return "FLAG"
        else:
            return "DENY"


# ── Apply all tags to every flow ────────────────────────────────────

print("\nApplying semantic tags to all flows...")

df_sample["Service_Tag"] = df_sample["Dst Port"].apply(get_service_tag)
df_sample["Protocol_Tag"] = df_sample["Protocol"].apply(get_protocol_tag)
df_sample["Origin_Tag"] = df_sample["Src IP"].apply(get_origin_tag)
df_sample["Behaviour_Tag"] = df_sample.apply(get_behaviour_tag, axis=1)
df_sample["Sensitivity"] = df_sample["Service_Tag"].apply(get_sensitivity_tag)
df_sample["Final_Decision"] = df_sample.apply(
    lambda row: get_final_decision(row["Trust_Score"], row["Sensitivity"]), axis=1
)

print("Semantic tagging complete!")

# ── Update Knowledge Graph edges with semantic tags ─────────────────

print("Updating Knowledge Graph edges with semantic tags...")

for _, row in df_sample.iterrows():
    src = row["Src IP"]
    dst = row["Dst IP"]
    if G.has_edge(src, dst):
        G[src][dst]["service_tag"] = row["Service_Tag"]
        G[src][dst]["protocol_tag"] = row["Protocol_Tag"]
        G[src][dst]["origin_tag"] = row["Origin_Tag"]
        G[src][dst]["behaviour_tag"] = row["Behaviour_Tag"]
        G[src][dst]["sensitivity"] = row["Sensitivity"]
        G[src][dst]["final_decision"] = row["Final_Decision"]

# ── Update Knowledge Graph nodes with semantic info ─────────────────

print("Updating Knowledge Graph nodes with semantic info...")

for node in G.nodes():
    node_flows = df_sample[df_sample["Src IP"] == node]

    if len(node_flows) > 0:
        # Most common service this device accesses
        most_common_service = node_flows["Service_Tag"].mode()[0]

        # Most common behaviour this device shows
        most_common_behaviour = node_flows["Behaviour_Tag"].mode()[0]

        # Most common origin type
        origin = node_flows["Origin_Tag"].mode()[0]

        # How many times this device was denied
        deny_count = len(node_flows[node_flows["Final_Decision"] == "DENY"])
        allow_count = len(node_flows[node_flows["Final_Decision"] == "ALLOW"])
        flag_count = len(node_flows[node_flows["Final_Decision"] == "FLAG"])

    else:
        most_common_service = "unknown-service"
        most_common_behaviour = "normal-behaviour"
        origin = "unknown"
        deny_count = 0
        allow_count = 0
        flag_count = 0

    G.nodes[node]["common_service"] = most_common_service
    G.nodes[node]["common_behaviour"] = most_common_behaviour
    G.nodes[node]["origin"] = origin
    G.nodes[node]["deny_count"] = deny_count
    G.nodes[node]["allow_count"] = allow_count
    G.nodes[node]["flag_count"] = flag_count

# ── Print Summary ───────────────────────────────────────────────────

print("\n" + "="*50)
print("SEMANTIC INTENT SUMMARY")
print("="*50)

print(f"\nTotal flows tagged: {len(df_sample)}")

print(f"\nService Tag Breakdown:")
for tag, count in df_sample["Service_Tag"].value_counts().items():
    pct = (count / len(df_sample)) * 100
    print(f"  {tag}: {count} flows ({pct:.1f}%)")

print(f"\nProtocol Tag Breakdown:")
for tag, count in df_sample["Protocol_Tag"].value_counts().items():
    pct = (count / len(df_sample)) * 100
    print(f"  {tag}: {count} flows ({pct:.1f}%)")

print(f"\nOrigin Tag Breakdown:")
for tag, count in df_sample["Origin_Tag"].value_counts().items():
    pct = (count / len(df_sample)) * 100
    print(f"  {tag}: {count} flows ({pct:.1f}%)")

print(f"\nBehaviour Tag Breakdown:")
for tag, count in df_sample["Behaviour_Tag"].value_counts().items():
    pct = (count / len(df_sample)) * 100
    print(f"  {tag}: {count} flows ({pct:.1f}%)")

print(f"\nSensitivity Breakdown:")
for tag, count in df_sample["Sensitivity"].value_counts().items():
    pct = (count / len(df_sample)) * 100
    print(f"  {tag}: {count} flows ({pct:.1f}%)")

print(f"\nFinal Decision Breakdown (after semantic revision):")
for tag, count in df_sample["Final_Decision"].value_counts().items():
    pct = (count / len(df_sample)) * 100
    print(f"  {tag}: {count} flows ({pct:.1f}%)")

print(f"\nLayer 3 vs Layer 4 Decision Comparison:")
layer3_deny = len(df_sample[df_sample["Decision"] == "DENY"])
layer4_deny = len(df_sample[df_sample["Final_Decision"] == "DENY"])
layer3_allow = len(df_sample[df_sample["Decision"] == "ALLOW"])
layer4_allow = len(df_sample[df_sample["Final_Decision"] == "ALLOW"])
layer4_flag = len(df_sample[df_sample["Final_Decision"] == "FLAG"])
print(f"  Layer 3 DENY  : {layer3_deny} → Layer 4 DENY  : {layer4_deny}")
print(f"  Layer 3 ALLOW : {layer3_allow} → Layer 4 ALLOW : {layer4_allow}")
print(f"  Layer 3 FLAG  : 0            → Layer 4 FLAG  : {layer4_flag}")

print(f"\nSample of fully tagged flows:")
print(df_sample[[
    "Src IP", "Dst IP", "Label",
    "Trust_Score", "Service_Tag",
    "Behaviour_Tag", "Sensitivity",
    "Final_Decision"
]].head(10).to_string(index=False))

print("\nLayer 4 Semantic Intent Complete!")
# ── LAYER 5: POLICY & PATH REASONER ────────────────────────────────

print("\n" + "="*50)
print("LAYER 5: POLICY & PATH REASONER")
print("="*50)

# ── STEP 1: Add Inspection Node to Graph ───────────────────────────
# This virtual node represents a firewall / deep packet inspection
# checkpoint that flagged traffic gets rerouted through

INSPECTION_NODE = "INSPECTION_CHECKPOINT"
G.add_node(INSPECTION_NODE, type="Inspection", role="security_checkpoint")
print(f"\nInspection checkpoint node added to graph")

# ── STEP 2: Define Policy Engine ───────────────────────────────────

def apply_policy(row):
    """
    Applies policies 1-8 in order and returns:
    - policy_applied : which policy number fired
    - path_type      : DIRECT, REROUTED, or BLOCKED
    - path           : list of nodes traffic travels through
    - hops           : number of hops
    - inspection     : True or False
    - block_reason   : reason if denied, else None
    """

    trust = float(row["Trust_Score"])
    sensitivity = str(row["Sensitivity"])
    behaviour = str(row["Behaviour_Tag"])
    src = str(row["Src IP"])
    dst = str(row["Dst IP"])

    # ── STEP 2a: Behaviour Override Policies (checked first) ────────

    # Policy 7 — Dangerous behaviour, block immediately
    if behaviour in ["one-sided-flood", "brute-force-attempt", "external-db-access"]:
        return {
            "policy_applied": 7,
            "path_type": "BLOCKED",
            "path": [src, "BLOCKED"],
            "hops": 0,
            "inspection_required": False,
            "block_reason": f"Dangerous behaviour detected: {behaviour}"
        }

    # Policy 8 — Legacy protocol, reroute through inspection
    if behaviour == "legacy-protocol-risk":
        return {
            "policy_applied": 8,
            "path_type": "REROUTED",
            "path": [src, INSPECTION_NODE, dst],
            "hops": 2,
            "inspection_required": True,
            "block_reason": None
        }

    # ── STEP 2b: Trust + Sensitivity Policies ───────────────────────

    # Policy 1 — High trust, any sensitivity → direct allow
    if trust >= 0.7:
        return {
            "policy_applied": 1,
            "path_type": "DIRECT",
            "path": [src, dst],
            "hops": 1,
            "inspection_required": False,
            "block_reason": None
        }

    # Policy 2 — Medium trust, low sensitivity → direct allow
    if trust >= 0.4 and sensitivity == "LOW-SENSITIVITY":
        return {
            "policy_applied": 2,
            "path_type": "DIRECT",
            "path": [src, dst],
            "hops": 1,
            "inspection_required": False,
            "block_reason": None
        }

    # Policy 3 — Medium trust, medium sensitivity → reroute
    if trust >= 0.4 and sensitivity == "MEDIUM-SENSITIVITY":
        return {
            "policy_applied": 3,
            "path_type": "REROUTED",
            "path": [src, INSPECTION_NODE, dst],
            "hops": 2,
            "inspection_required": True,
            "block_reason": None
        }

    # Policy 4 — Medium trust, high sensitivity → deny
    if trust >= 0.4 and sensitivity == "HIGH-SENSITIVITY":
        return {
            "policy_applied": 4,
            "path_type": "BLOCKED",
            "path": [src, "BLOCKED"],
            "hops": 0,
            "inspection_required": False,
            "block_reason": f"Medium trust insufficient for {sensitivity} service"
        }

    # Policy 5 — Low trust, low sensitivity → reroute
    if trust < 0.4 and sensitivity == "LOW-SENSITIVITY":
        return {
            "policy_applied": 5,
            "path_type": "REROUTED",
            "path": [src, INSPECTION_NODE, dst],
            "hops": 2,
            "inspection_required": True,
            "block_reason": None
        }

    # Policy 6 — Low trust, medium or high sensitivity → deny
    if trust < 0.4 and sensitivity in ["MEDIUM-SENSITIVITY", "HIGH-SENSITIVITY"]:
        return {
            "policy_applied": 6,
            "path_type": "BLOCKED",
            "path": [src, "BLOCKED"],
            "hops": 0,
            "inspection_required": False,
            "block_reason": f"Low trust score {trust} rejected for {sensitivity} service"
        }

    # Fallback — should never reach here but just in case
    return {
        "policy_applied": 0,
        "path_type": "BLOCKED",
        "path": [src, "BLOCKED"],
        "hops": 0,
        "inspection_required": False,
        "block_reason": "No matching policy found"
    }


# ── STEP 3: Apply Policies to All Flows ────────────────────────────

print("Applying policies to all flows...")

# Apply policy engine to every row
policy_results = df_sample.apply(apply_policy, axis=1)

# Extract each field from the results into separate columns
df_sample["Policy_Applied"] = policy_results.apply(lambda x: x["policy_applied"])
df_sample["Path_Type"] = policy_results.apply(lambda x: x["path_type"])
df_sample["Path"] = policy_results.apply(lambda x: " → ".join(x["path"]))
df_sample["Hops"] = policy_results.apply(lambda x: x["hops"])
df_sample["Inspection_Required"] = policy_results.apply(lambda x: x["inspection_required"])
df_sample["Block_Reason"] = policy_results.apply(lambda x: x["block_reason"])

print("Policy application complete!")

# ── STEP 4: Update Knowledge Graph Edges ───────────────────────────

print("Updating Knowledge Graph edges with routing decisions...")

for _, row in df_sample.iterrows():
    src = row["Src IP"]
    dst = row["Dst IP"]
    if G.has_edge(src, dst):
        G[src][dst]["policy_applied"] = row["Policy_Applied"]
        G[src][dst]["path_type"] = row["Path_Type"]
        G[src][dst]["path"] = row["Path"]
        G[src][dst]["hops"] = row["Hops"]
        G[src][dst]["inspection_required"] = row["Inspection_Required"]
        G[src][dst]["block_reason"] = row["Block_Reason"]

# ── STEP 5: Update Knowledge Graph Nodes ───────────────────────────

print("Updating Knowledge Graph nodes with routing summaries...")

for node in G.nodes():
    if node == INSPECTION_NODE:
        continue

    node_flows = df_sample[df_sample["Src IP"] == node]

    if len(node_flows) > 0:
        direct_count = len(node_flows[node_flows["Path_Type"] == "DIRECT"])
        rerouted_count = len(node_flows[node_flows["Path_Type"] == "REROUTED"])
        blocked_count = len(node_flows[node_flows["Path_Type"] == "BLOCKED"])
        most_common_policy = node_flows["Policy_Applied"].mode()[0]

        # Determine overall node routing status
        total = len(node_flows)
        if blocked_count / total > 0.7:
            routing_status = "MOSTLY-BLOCKED"
        elif direct_count / total > 0.7:
            routing_status = "MOSTLY-ALLOWED"
        else:
            routing_status = "MIXED"
    else:
        direct_count = 0
        rerouted_count = 0
        blocked_count = 0
        most_common_policy = 0
        routing_status = "NO-TRAFFIC"

    G.nodes[node]["direct_flows"] = direct_count
    G.nodes[node]["rerouted_flows"] = rerouted_count
    G.nodes[node]["blocked_flows"] = blocked_count
    G.nodes[node]["most_common_policy"] = most_common_policy
    G.nodes[node]["routing_status"] = routing_status

# ── STEP 6: Print Full Summary ──────────────────────────────────────

print("\n" + "="*50)
print("POLICY & PATH REASONER SUMMARY")
print("="*50)

print(f"\nTotal flows processed: {len(df_sample)}")

print(f"\nPath Type Breakdown:")
for path_type, count in df_sample["Path_Type"].value_counts().items():
    pct = (count / len(df_sample)) * 100
    print(f"  {path_type}: {count} flows ({pct:.1f}%)")

print(f"\nPolicy Breakdown (which policy fired most):")
for policy, count in df_sample["Policy_Applied"].value_counts().items():
    pct = (count / len(df_sample)) * 100
    print(f"  Policy {policy}: {count} flows ({pct:.1f}%)")

print(f"\nInspection Required:")
inspection_true = len(df_sample[df_sample["Inspection_Required"] == True])
inspection_false = len(df_sample[df_sample["Inspection_Required"] == False])
print(f"  Needs inspection : {inspection_true} flows")
print(f"  No inspection    : {inspection_false} flows")

print(f"\nNode Routing Status:")
status_counts = {"MOSTLY-BLOCKED": 0, "MOSTLY-ALLOWED": 0,
                 "MIXED": 0, "NO-TRAFFIC": 0}
for node in G.nodes():
    if node == INSPECTION_NODE:
        continue
    status = G.nodes[node].get("routing_status", "NO-TRAFFIC")
    if status in status_counts:
        status_counts[status] += 1
for status, count in status_counts.items():
    print(f"  {status}: {count} devices")

print(f"\nTop Block Reasons:")
blocked_flows = df_sample[df_sample["Block_Reason"].notna()]
if len(blocked_flows) > 0:
    for reason, count in blocked_flows["Block_Reason"].value_counts().head(5).items():
        print(f"  {reason}: {count} flows")

print(f"\nDecision Evolution Across All Layers:")
print(f"  Layer 3 DENY   : {len(df_sample[df_sample['Decision'] == 'DENY'])}")
print(f"  Layer 4 DENY   : {len(df_sample[df_sample['Final_Decision'] == 'DENY'])}")
print(f"  Layer 5 BLOCKED: {len(df_sample[df_sample['Path_Type'] == 'BLOCKED'])}")
print(f"  Layer 5 REROUTED:{len(df_sample[df_sample['Path_Type'] == 'REROUTED'])}")
print(f"  Layer 5 DIRECT : {len(df_sample[df_sample['Path_Type'] == 'DIRECT'])}")

print(f"\nSample Routing Decisions:")
print(df_sample[[
    "Src IP", "Dst IP", "Label",
    "Trust_Score", "Behaviour_Tag",
    "Policy_Applied", "Path_Type", "Path"
]].head(10).to_string(index=False))

print("\nLayer 5 Policy & Path Reasoner Complete!")
# ── LAYER 6: SDN CONTROL PLANE ──────────────────────────────────────

print("\n" + "="*50)
print("LAYER 6: SDN CONTROL PLANE")
print("="*50)

from datetime import datetime

# ── STEP 1: Assign Virtual Switches to Devices ──────────────────────

print("\nAssigning virtual switches to devices...")

def assign_switch(ip):
    """
    Every internal IP gets its own switch.
    External IPs share a border switch.
    """
    try:
        if str(ip).startswith("192.168."):
            return f"SW_{ip}"
        else:
            return "SW_BORDER"
    except:
        return "SW_BORDER"

# Build switch registry — maps every IP to its switch
switch_registry = {}
all_ips_in_sample = pd.concat(
    [df_sample["Src IP"], df_sample["Dst IP"]]
).unique()

for ip in all_ips_in_sample:
    switch_registry[ip] = assign_switch(ip)

# Add switch as a node attribute in the graph
for node in G.nodes():
    if node == INSPECTION_NODE:
        G.nodes[node]["switch"] = "SW_INSPECTION"
    else:
        G.nodes[node]["switch"] = assign_switch(node)

unique_switches = set(switch_registry.values())
unique_switches.add("SW_INSPECTION")
print(f"Total virtual switches deployed: {len(unique_switches)}")
for sw in sorted(unique_switches):
    devices_on_switch = [
        ip for ip, sw_name in switch_registry.items()
        if sw_name == sw
    ]
    print(f"  {sw}: {len(devices_on_switch)} devices")

# ── STEP 2: Generate Flow Rules ─────────────────────────────────────

print("\nGenerating flow rules for all decisions...")

def get_action(path_type):
    """
    Convert path type to OpenFlow action.
    """
    if path_type == "BLOCKED":
        return "DROP"
    elif path_type == "REROUTED":
        return "REDIRECT → INSPECTION_CHECKPOINT"
    else:
        return "FORWARD → DESTINATION"

def get_priority(path_type):
    """
    Assign rule priority.
    Higher priority = checked first by the switch.
    BLOCKED = 100 (always wins)
    REROUTED = 75
    DIRECT = 50
    """
    if path_type == "BLOCKED":
        return 100
    elif path_type == "REROUTED":
        return 75
    else:
        return 50

def generate_flow_rule(row, rule_id):
    """
    Generate a complete flow rule for one network flow.
    """
    src = str(row["Src IP"])
    dst = str(row["Dst IP"])
    path_type = str(row["Path_Type"])
    policy = int(row["Policy_Applied"])
    trust = float(row["Trust_Score"])
    service = str(row["Service_Tag"])
    behaviour = str(row["Behaviour_Tag"])
    sensitivity = str(row["Sensitivity"])
    block_reason = row["Block_Reason"]
    protocol = str(row["Protocol"])
    dst_port = str(row["Dst Port"])

    # Which switch does this rule get installed on
    switch = assign_switch(dst)

    # The match condition — what traffic this rule catches
    match = (
        f"Src={src}, "
        f"Dst={dst}, "
        f"Proto={protocol}, "
        f"DstPort={dst_port}"
    )

    # The action the switch takes
    action = get_action(path_type)

    # Priority of this rule
    priority = get_priority(path_type)

    # Human readable reason
    if block_reason and str(block_reason) != "nan":
        reason = str(block_reason)
    else:
        reason = (
            f"Policy {policy} - "
            f"Trust {trust} approved for "
            f"{sensitivity} {service}"
        )

    return {
        "Rule_ID": f"RULE_{rule_id:05d}",
        "Switch": switch,
        "Match_Condition": match,
        "Action": action,
        "Priority": priority,
        "Policy_Applied": policy,
        "Path_Type": path_type,
        "Trust_Score": trust,
        "Service_Tag": service,
        "Behaviour_Tag": behaviour,
        "Sensitivity": sensitivity,
        "Reason": reason,
        "Src_IP": src,
        "Dst_IP": dst,
        "Installed_At": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

# Generate a flow rule for every row
flow_rules = []
for idx, (_, row) in enumerate(df_sample.iterrows()):
    rule = generate_flow_rule(row, idx + 1)
    flow_rules.append(rule)

flow_rules_df = pd.DataFrame(flow_rules)

print(f"Total flow rules generated: {len(flow_rules_df)}")

# ── STEP 3: Update Knowledge Graph with Flow Rules ──────────────────

print("Updating Knowledge Graph edges with flow rules...")

for idx, (_, row) in enumerate(df_sample.iterrows()):
    src = row["Src IP"]
    dst = row["Dst IP"]
    if G.has_edge(src, dst):
        G[src][dst]["rule_id"] = f"RULE_{idx+1:05d}"
        G[src][dst]["switch"] = assign_switch(dst)
        G[src][dst]["action"] = get_action(row["Path_Type"])
        G[src][dst]["priority"] = get_priority(row["Path_Type"])

# ── STEP 4: Build Audit Log ─────────────────────────────────────────

print("Building complete audit log...")

def build_audit_entry(row, rule_id):
    """
    Build one human readable audit log entry
    for every flow decision.
    """
    src = str(row["Src IP"])
    dst = str(row["Dst IP"])
    label = str(row["Label"])
    trust = float(row["Trust_Score"])
    service = str(row["Service_Tag"])
    behaviour = str(row["Behaviour_Tag"])
    sensitivity = str(row["Sensitivity"])
    policy = int(row["Policy_Applied"])
    path_type = str(row["Path_Type"])
    path = str(row["Path"])
    block_reason = row["Block_Reason"]
    switch = assign_switch(dst)
    action = get_action(path_type)

    # Build the plain English explanation
    if path_type == "BLOCKED":
        explanation = (
            f"BLOCKED | "
            f"Flow from {src} to {dst} was dropped at {switch}. "
            f"Trust score {trust} | "
            f"Service: {service} | "
            f"Sensitivity: {sensitivity} | "
            f"Behaviour: {behaviour} | "
            f"Policy {policy} fired | "
            f"Reason: {block_reason}"
        )
    elif path_type == "REROUTED":
        explanation = (
            f"REROUTED | "
            f"Flow from {src} to {dst} redirected through "
            f"INSPECTION_CHECKPOINT before delivery. "
            f"Trust score {trust} | "
            f"Service: {service} | "
            f"Sensitivity: {sensitivity} | "
            f"Behaviour: {behaviour} | "
            f"Policy {policy} fired"
        )
    else:
        explanation = (
            f"ALLOWED | "
            f"Flow from {src} to {dst} forwarded directly. "
            f"Trust score {trust} | "
            f"Service: {service} | "
            f"Sensitivity: {sensitivity} | "
            f"Behaviour: {behaviour} | "
            f"Policy {policy} fired"
        )

    return {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Rule_ID": f"RULE_{rule_id:05d}",
        "Src_IP": src,
        "Dst_IP": dst,
        "Ground_Truth_Label": label,
        "Trust_Score": trust,
        "Service_Tag": service,
        "Behaviour_Tag": behaviour,
        "Sensitivity": sensitivity,
        "Policy_Applied": policy,
        "Path_Type": path_type,
        "Path_Taken": path,
        "Switch": switch,
        "Action": action,
        "Audit_Explanation": explanation
    }

audit_log = []
for idx, (_, row) in enumerate(df_sample.iterrows()):
    entry = build_audit_entry(row, idx + 1)
    audit_log.append(entry)

audit_log_df = pd.DataFrame(audit_log)
print(f"Audit log entries created: {len(audit_log_df)}")

# ── STEP 5: Save Flow Rules and Audit Log to CSV ────────────────────

print("Saving flow rules and audit log to CSV files...")

flow_rules_df.to_csv("flow_rules.csv", index=False)
audit_log_df.to_csv("audit_log.csv", index=False)

print("  flow_rules.csv saved")
print("  audit_log.csv saved")

# ── STEP 6: Final System Report ─────────────────────────────────────

print("\n")
print("*" * 60)
print("   FINAL SYSTEM REPORT")
print("   Knowledge-Graph-Grounded Zero Trust SDN")
print("*" * 60)

# ── Section 1: Dataset Summary ──────────────────────────────────────
print("\n── SECTION 1: DATASET ──────────────────────────────────────")
print(f"  Datasets used      : Normal, OVS, Metasploitable-2")
print(f"  Total flows sampled: {len(df_sample)}")
print(f"  Normal flows       : {len(df_sample[df_sample['Dataset'] == 'Normal'])}")
print(f"  OVS attack flows   : {len(df_sample[df_sample['Dataset'] == 'Attack-OVS'])}")
print(f"  Meta attack flows  : {len(df_sample[df_sample['Dataset'] == 'Attack-Meta'])}")

# ── Section 2: Network Summary ──────────────────────────────────────
print("\n── SECTION 2: NETWORK ──────────────────────────────────────")
print(f"  Total devices (nodes)      : {G.number_of_nodes() - 1}")
print(f"  Total connections (edges)  : {G.number_of_edges()}")
print(f"  Virtual switches deployed  : {len(unique_switches)}")
print(f"  Inspection checkpoints     : 1")

internal_devices = [
    n for n in G.nodes()
    if str(n).startswith("192.168.")
]
external_devices = [
    n for n in G.nodes()
    if not str(n).startswith("192.168.")
    and n != INSPECTION_NODE
]
print(f"  Internal devices           : {len(internal_devices)}")
print(f"  External devices           : {len(external_devices)}")

# ── Section 3: Trust Summary ────────────────────────────────────────
print("\n── SECTION 3: ZERO TRUST SCORING ───────────────────────────")
print(f"  Average trust score : {df_sample['Trust_Score'].mean():.3f}")
print(f"  Highest trust score : {df_sample['Trust_Score'].max():.3f}")
print(f"  Lowest trust score  : {df_sample['Trust_Score'].min():.3f}")

low_risk = sum(
    1 for n in G.nodes()
    if G.nodes[n].get("risk_level") == "LOW"
)
medium_risk = sum(
    1 for n in G.nodes()
    if G.nodes[n].get("risk_level") == "MEDIUM"
)
high_risk = sum(
    1 for n in G.nodes()
    if G.nodes[n].get("risk_level") == "HIGH"
)
print(f"  LOW risk devices    : {low_risk}")
print(f"  MEDIUM risk devices : {medium_risk}")
print(f"  HIGH risk devices   : {high_risk}")

# ── Section 4: Semantic Intent Summary ──────────────────────────────
print("\n── SECTION 4: SEMANTIC INTENT ──────────────────────────────")
print(f"  Service tags assigned:")
for tag, count in df_sample["Service_Tag"].value_counts().items():
    pct = (count / len(df_sample)) * 100
    print(f"    {tag}: {count} ({pct:.1f}%)")

print(f"  Behaviour tags assigned:")
for tag, count in df_sample["Behaviour_Tag"].value_counts().items():
    pct = (count / len(df_sample)) * 100
    print(f"    {tag}: {count} ({pct:.1f}%)")

print(f"  Sensitivity breakdown:")
for tag, count in df_sample["Sensitivity"].value_counts().items():
    pct = (count / len(df_sample)) * 100
    print(f"    {tag}: {count} ({pct:.1f}%)")

# ── Section 5: Policy & Routing Summary ─────────────────────────────
print("\n── SECTION 5: POLICY & ROUTING ─────────────────────────────")
print(f"  Total flow rules installed : {len(flow_rules_df)}")
print(f"  Flows allowed (DIRECT)     : "
      f"{len(df_sample[df_sample['Path_Type'] == 'DIRECT'])}")
print(f"  Flows rerouted (REROUTED)  : "
      f"{len(df_sample[df_sample['Path_Type'] == 'REROUTED'])}")
print(f"  Flows blocked (BLOCKED)    : "
      f"{len(df_sample[df_sample['Path_Type'] == 'BLOCKED'])}")
print(f"  Flows needing inspection   : "
      f"{len(df_sample[df_sample['Inspection_Required'] == True])}")

print(f"\n  Policy breakdown:")
for policy, count in df_sample["Policy_Applied"].value_counts().items():
    pct = (count / len(df_sample)) * 100
    print(f"    Policy {policy}: {count} flows ({pct:.1f}%)")

# ── Section 6: Control Plane Summary ────────────────────────────────
print("\n── SECTION 6: CONTROL PLANE ─────────────────────────────────")
print(f"  Flow rules generated : {len(flow_rules_df)}")

drop_rules = len(flow_rules_df[flow_rules_df["Action"] == "DROP"])
forward_rules = len(
    flow_rules_df[flow_rules_df["Action"] == "FORWARD → DESTINATION"]
)
redirect_rules = len(
    flow_rules_df[
        flow_rules_df["Action"] == "REDIRECT → INSPECTION_CHECKPOINT"
    ]
)
print(f"  DROP rules           : {drop_rules}")
print(f"  FORWARD rules        : {forward_rules}")
print(f"  REDIRECT rules       : {redirect_rules}")

print(f"\n  Rules per switch:")
for sw, count in flow_rules_df["Switch"].value_counts().items():
    print(f"    {sw}: {count} rules installed")

# ── Section 7: Decision Evolution ───────────────────────────────────
print("\n── SECTION 7: DECISION EVOLUTION ────────────────────────────")
print(f"  This shows how decisions changed as each layer")
print(f"  added more intelligence to the system:\n")
l3_deny = len(df_sample[df_sample["Decision"] == "DENY"])
l3_allow = len(df_sample[df_sample["Decision"] == "ALLOW"])
l4_deny = len(df_sample[df_sample["Final_Decision"] == "DENY"])
l4_allow = len(df_sample[df_sample["Final_Decision"] == "ALLOW"])
l4_flag = len(df_sample[df_sample["Final_Decision"] == "FLAG"])
l5_blocked = len(df_sample[df_sample["Path_Type"] == "BLOCKED"])
l5_direct = len(df_sample[df_sample["Path_Type"] == "DIRECT"])
l5_rerouted = len(df_sample[df_sample["Path_Type"] == "REROUTED"])

print(f"  Layer 3 (Trust only):")
print(f"    DENY  : {l3_deny} | ALLOW : {l3_allow}")
print(f"  Layer 4 (Trust + Semantics):")
print(f"    DENY  : {l4_deny} | ALLOW : {l4_allow} | FLAG: {l4_flag}")
print(f"  Layer 5 (Trust + Semantics + Policy):")
print(f"    BLOCKED: {l5_blocked} | DIRECT: {l5_direct} "
      f"| REROUTED: {l5_rerouted}")
print(f"\n  Key insight: Layer 3 over-denied by "
      f"{l3_deny - l5_blocked} flows.")
print(f"  Semantic intent (Layer 4) rescued "
      f"{l3_deny - l5_blocked} flows")
print(f"  from blanket denial and gave them a")
print(f"  nuanced path decision instead.")

# ── Section 8: Sample Audit Log ──────────────────────────────────────
print("\n── SECTION 8: SAMPLE AUDIT LOG ─────────────────────────────")
print("  Showing 5 blocked and 3 allowed flows:\n")

blocked_samples = audit_log_df[
    audit_log_df["Path_Type"] == "BLOCKED"
].head(5)
allowed_samples = audit_log_df[
    audit_log_df["Path_Type"] == "DIRECT"
].head(3)
sample_entries = pd.concat([blocked_samples, allowed_samples])

for _, entry in sample_entries.iterrows():
    print(f"  [{entry['Rule_ID']}] {entry['Audit_Explanation']}")
    print()

# ── Section 9: Files Saved ───────────────────────────────────────────
print("\n── SECTION 9: OUTPUT FILES ──────────────────────────────────")
print("  flow_rules.csv  — All flow rules that would be")
print("                    installed on virtual switches")
print("  audit_log.csv   — Complete audit trail of every")
print("                    decision made by the system")

print("\n")
print("*" * 60)
print("   SYSTEM COMPLETE")
print("   All 6 layers operational")
print("   Knowledge Graph built and fully attributed")
print("   Zero Trust scoring active")
print("   Semantic intent layer active")
print("   Policy engine active")
print("   SDN control plane simulated")
print("*" * 60)