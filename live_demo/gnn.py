"""A real graph neural network for Layer 3: GraphSAGE edge classification (PyTorch Geometric).

The Knowledge Graph is turned into a graph the network trains on:
  nodes  devices (IP, or IP@MAC) and, when known, network cards (MAC) - so one NIC using many
         IPs (spoofing) is a visible structure, not a hand-written rule
  edges  flows (device -> destination) carrying the flow's own features, plus HAS_IP edges
         linking each MAC to the device IPs it used

Model (all trained end to end):
  1. an edge encoder turns each flow's features into a vector
  2. every node starts from the mean of its outgoing and incoming encoded flows + its degrees
  3. two GraphSAGE layers pass messages between neighbouring nodes (learned aggregation)
  4. each flow is scored from [source node, destination node, the flow itself] -> P(attack)

No hand-made neighbourhood features (fan-out counts, IPs-per-MAC, ...) go in: the network has to
learn those patterns from the structure. Trust = 1 - P(attack).
"""
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import scatter

torch.set_num_threads(4)


def build_graph(src, dst, edge_feats, internal, src_macs=None, y=None, mask=None):
    """src, dst: node names per flow; edge_feats: (n_flows, d) array; internal(name) -> bool;
    src_macs: optional MAC per flow (adds MAC nodes + HAS_IP edges); y/mask: labels, which flows count."""
    names = {}
    idx = lambda n: names.setdefault(n, len(names))
    s = np.array([idx(a) for a in src], dtype=np.int64)
    d = np.array([idx(b) for b in dst], dtype=np.int64)
    feats = np.asarray(edge_feats, dtype=np.float32)
    n_flow = len(s)
    flow_flag = np.ones((n_flow, 1), np.float32)
    if src_macs is not None:
        pairs = sorted({(m, a) for m, a in zip(src_macs, src)})
        ms = np.array([idx("mac:" + m) for m, a in pairs], dtype=np.int64)
        md = np.array([names[a] for m, a in pairs], dtype=np.int64)
        s, d = np.r_[s, ms], np.r_[d, md]
        feats = np.r_[feats, np.zeros((len(pairs), feats.shape[1]), np.float32)]
        flow_flag = np.r_[flow_flag, np.zeros((len(pairs), 1), np.float32)]
    n = len(names)
    out_deg = np.bincount(s[:n_flow], minlength=n)
    in_deg = np.bincount(d[:n_flow], minlength=n)
    out_nb = np.bincount(np.unique(np.c_[s[:n_flow], d[:n_flow]], axis=0)[:, 0], minlength=n) if n_flow else np.zeros(n)
    in_nb = np.bincount(np.unique(np.c_[s[:n_flow], d[:n_flow]], axis=0)[:, 1], minlength=n) if n_flow else np.zeros(n)
    links = np.bincount(np.r_[s[n_flow:], d[n_flow:]], minlength=n) if len(s) > n_flow else np.zeros(n)
    inv = sorted(names, key=names.get)
    x = np.c_[np.log1p(out_deg), np.log1p(in_deg), np.log1p(out_nb), np.log1p(in_nb), np.log1p(links),
              [float(internal(v)) for v in inv], [float(v.startswith("mac:")) for v in inv]].astype(np.float32)
    data = Data(x=torch.tensor(x), edge_index=torch.tensor(np.vstack([s, d])),
                edge_attr=torch.tensor(np.c_[feats, flow_flag]), num_nodes=n)
    data.n_flow = n_flow
    data.y = torch.tensor(np.zeros(n_flow) if y is None else np.asarray(y), dtype=torch.float32)
    data.flow_mask = torch.tensor(np.ones(n_flow, bool) if mask is None else np.asarray(mask, bool))
    return data


class EdgeGNN(nn.Module):
    """use_dst: score a flow with its destination node's representation too.
    mp: "all"  message passing over every edge (flows + NIC links)
        "nic"  message passing only along NIC->IP links, so a client's representation cannot absorb
               the neighbourhood of a server it talks to (the guilt-by-association path)"""

    def __init__(self, node_in, edge_in, hidden=64, use_dst=True, mp="all"):
        super().__init__()
        self.use_dst, self.mp = use_dst, mp
        self.edge_enc = nn.Sequential(nn.Linear(edge_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.node_in = nn.Linear(node_in + 2 * hidden, hidden)
        self.conv1 = SAGEConv(hidden, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.head = nn.Sequential(nn.Linear((3 if use_dst else 2) * hidden, hidden), nn.ReLU(),
                                  nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, data):
        ei, n = data.edge_index, data.num_nodes
        e = self.edge_enc(data.edge_attr)
        out_mean = scatter(e, ei[0], dim=0, dim_size=n, reduce="mean")
        in_mean = scatter(e, ei[1], dim=0, dim_size=n, reduce="mean")
        h = torch.relu(self.node_in(torch.cat([data.x, out_mean, in_mean], 1)))
        is_flow = data.edge_attr[:, -1] > 0.5
        mp_edges = ei if self.mp == "all" else ei[:, ~is_flow]
        both = torch.cat([mp_edges, mp_edges.flip(0)], 1)  # messages flow both ways along each edge
        h = torch.relu(self.conv1(h, both)) + h
        h = torch.relu(self.conv2(h, both)) + h
        src, dst = ei[0][is_flow], ei[1][is_flow]
        parts = [h[src], h[dst], e[is_flow]] if self.use_dst else [h[src], e[is_flow]]
        return self.head(torch.cat(parts, 1)).squeeze(-1)


class GNNTrust:
    """Fit / predict wrapper: standardises flow features, balances classes, trains with Adam."""

    def __init__(self, hidden=64, epochs=60, lr=3e-3, seed=0, use_dst=True, mp="all"):
        self.hidden, self.epochs, self.lr, self.seed = hidden, epochs, lr, seed
        self.use_dst, self.mp = use_dst, mp
        self.model, self.mu, self.sd = None, None, None

    def _norm(self, g):
        g = g.clone()
        flow = g.edge_attr[:, -1:] > 0.5
        g.edge_attr = torch.cat([torch.where(flow, (g.edge_attr[:, :-1] - self.mu) / self.sd, 0.0),
                                 g.edge_attr[:, -1:]], 1)
        return g

    def fit(self, graphs, batch_size=16, verbose=False):
        torch.manual_seed(self.seed)
        flows = torch.cat([g.edge_attr[: g.n_flow, :-1][g.flow_mask] for g in graphs])
        self.mu, self.sd = flows.mean(0), flows.std(0).clamp_min(1e-6)
        ys = torch.cat([g.y[g.flow_mask] for g in graphs])
        pos = ys.mean().clamp(0.01, 0.99)
        weight = {1: 0.5 / pos, 0: 0.5 / (1 - pos)}      # balance attack vs normal
        graphs = [self._norm(g) for g in graphs]
        self.model = EdgeGNN(graphs[0].x.shape[1], graphs[0].edge_attr.shape[1], self.hidden,
                             self.use_dst, self.mp)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        loader = DataLoader(graphs, batch_size=batch_size, shuffle=True)
        self.losses = []
        for epoch in range(self.epochs):
            self.model.train()
            total = 0.0
            for b in loader:
                logit = self.model(b)[b.flow_mask]
                y = b.y[b.flow_mask]
                w = torch.where(y > 0.5, weight[1], weight[0])
                loss = nn.functional.binary_cross_entropy_with_logits(logit, y, weight=w)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()
            self.losses.append(total / len(loader))
            if verbose and epoch % 10 == 0:
                print(f"  epoch {epoch:3d} loss {self.losses[-1]:.4f}")
        return self

    @torch.no_grad()
    def predict(self, graph):
        """P(attack) for every flow edge of graph."""
        self.model.eval()
        return torch.sigmoid(self.model(self._norm(graph))).numpy()

    def save(self, path, columns):
        torch.save({"state": self.model.state_dict(), "mu": self.mu, "sd": self.sd, "hidden": self.hidden,
                    "node_in": self.model.node_in.in_features - 2 * self.hidden,
                    "edge_in": self.model.edge_enc[0].in_features, "columns": columns,
                    "use_dst": self.use_dst, "mp": self.mp}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, weights_only=False)
        obj = cls(hidden=ck["hidden"], use_dst=ck.get("use_dst", True), mp=ck.get("mp", "all"))
        obj.model = EdgeGNN(ck["node_in"], ck["edge_in"], ck["hidden"], obj.use_dst, obj.mp)
        obj.model.load_state_dict(ck["state"])
        obj.mu, obj.sd, obj.columns = ck["mu"], ck["sd"], ck["columns"]
        return obj
