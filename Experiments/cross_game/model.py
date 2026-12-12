"""Shared candidate actor with pairwise and hypergraph message passing."""

from collections import Counter
from dataclasses import dataclass, fields
from functools import lru_cache

import torch
from torch import nn

from hgnn_boardgame.population import state_hash
from hgnn_boardgame.storage import atomic_torch_save
from .encoding import EVENT_WIDTH, GLOBAL_WIDTH, NODE_WIDTH, SCHEMA, SCHEMA_HASH
from .relations import AFFECTED, KINDS, SOURCE, TARGET

RELATION_WIDTH = len(KINDS) + 4


def metadata(kind, size, role):
    return [*(kind == k for k in KINDS), size / (size + 1),
            *(bool(role & bit) for bit in (SOURCE, TARGET, AFFECTED))]


@dataclass
class Links:
    source: torch.Tensor
    target: torch.Tensor
    from_features: torch.Tensor
    to_features: torch.Tensor
    weight: torch.Tensor
    groups: int


@lru_cache(maxsize=256)
def links(relations, encoder):
    rows = Counter()
    if encoder == "gnn":
        for relation in relations:
            members = relation.members
            for src, src_role in members:
                for dst, dst_role in members:
                    if src != dst or len(members) == 1:
                        rows[src, dst, relation.kind, len(members), src_role, dst_role] += 1
    else:
        for i, relation in enumerate(relations):
            for node, role in relation.members:
                rows[node, i, relation.kind, len(relation.members), role, role] += 1
    source, target, from_features, to_features, weight = [], [], [], [], []
    for (a, b, kind, size, from_role, to_role), count in rows.items():
        source.append(a)
        target.append(b)
        from_features.append(metadata(kind, size, from_role))
        to_features.append(metadata(kind, size, to_role))
        weight.append(count)
    return Links(torch.tensor(source, dtype=torch.long), torch.tensor(target, dtype=torch.long),
                 torch.tensor(from_features, dtype=torch.float32).reshape(-1, RELATION_WIDTH),
                 torch.tensor(to_features, dtype=torch.float32).reshape(-1, RELATION_WIDTH),
                 torch.tensor(weight, dtype=torch.float32), len(relations) if encoder == "hgnn" else 0)


@dataclass
class Batch:
    nodes: torch.Tensor
    public: torch.Tensor
    graph: Links
    node_board: torch.Tensor
    candidate_board: torch.Tensor
    action_from: torch.Tensor
    action_to: torch.Tensor
    related_node: torch.Tensor
    related_action: torch.Tensor
    event_from: torch.Tensor
    event_to: torch.Tensor
    events: torch.Tensor
    event_lengths: torch.Tensor
    action_offsets: tuple[int, ...]

    def to(self, device):
        graph = Links(*(getattr(self.graph, field.name).to(device) if field.name != "groups" else self.graph.groups
                        for field in fields(self.graph)))
        return Batch(*(graph if field.name == "graph" else self.action_offsets if field.name == "action_offsets"
                       else getattr(self, field.name).to(device) for field in fields(self)))


def pack(observations, encoder):
    node_start = group_start = 0
    source, target, from_features, to_features, weights = [], [], [], [], []
    node_board, candidate_board = [], []
    act_from, act_to, related_node, related_action = [], [], [], []
    events = []
    offsets = [0]

    for board_index, obs in enumerate(observations):
        for group_tuple in (obs.static, obs.dynamic):
            block = links(group_tuple, encoder)
            source.append(block.source + node_start)
            target.append(block.target + (group_start if encoder == "hgnn" else node_start))
            group_start += block.groups
            from_features.append(block.from_features)
            to_features.append(block.to_features)
            weights.append(block.weight)
        node_board.extend([board_index] * len(obs.nodes))
        for move in obs.candidates:
            act_from.append(move.source + node_start if move.source >= 0 else -1)
            act_to.append(move.target + node_start if move.target >= 0 else -1)
            related_node.extend(node + node_start for node in move.related)
            related_action.extend([len(events)] * len(move.related))
            candidate_board.append(board_index)
            events.append([(event.source + node_start if event.source >= 0 else -1,
                            event.target + node_start if event.target >= 0 else -1,
                            event.features) for event in move.events])
        offsets.append(len(events))
        node_start += len(obs.nodes)

    steps = max(map(len, events))
    size = (len(events), steps)
    last = torch.tensor([len(row) - 1 for row in events], dtype=torch.long)
    event_from = torch.full(size, -1, dtype=torch.long)
    event_to = torch.full(size, -1, dtype=torch.long)
    event_values = torch.zeros((*size, EVENT_WIDTH))
    rows, columns, src, dst, features = [], [], [], [], []
    for i, candidate in enumerate(events):
        for j, (a, b, feat) in enumerate(candidate):
            rows.append(i)
            columns.append(j)
            src.append(a)
            dst.append(b)
            features.append(feat)
    event_from[rows, columns] = torch.tensor(src, dtype=torch.long)
    event_to[rows, columns] = torch.tensor(dst, dtype=torch.long)
    event_values[rows, columns] = torch.tensor(features)

    graph = Links(torch.cat(source), torch.cat(target), torch.cat(from_features),
                  torch.cat(to_features), torch.cat(weights), group_start)
    integers = (node_board, candidate_board, act_from, act_to, related_node, related_action)
    return Batch(torch.cat([obs.nodes for obs in observations]),
                 torch.stack([obs.public for obs in observations]), graph,
                 *(torch.tensor(values, dtype=torch.long) for values in integers),
                 event_from, event_to, event_values, last, tuple(offsets))


def sum_by(values, indices, size):
    out = values.new_zeros((size, *values.shape[1:]))
    return out.index_add_(0, indices, values)


def mean_by(values, indices, size, weight=None):
    if weight is None:
        weight = values.new_ones(len(indices))
    counts = sum_by(weight, indices, size).clamp_min_(1)
    return sum_by(values * weight[:, None], indices, size) / counts[:, None]


class RelationLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.send = nn.Linear(width + RELATION_WIDTH, width)
        self.receive = nn.Linear(width + RELATION_WIDTH, width)
        self.update = nn.Linear(2 * width, width)

    def forward(self, nodes, graph, encoder):
        message = self.send(torch.cat((nodes[graph.source], graph.from_features), -1)).relu()
        if encoder == "hgnn":
            # Retain each rule group's identity through the nonlinear receive
            # step. Exclude the recipient above singleton groups, like GNN.
            sums = sum_by(message, graph.target, graph.groups)[graph.target]
            counts = sum_by(graph.weight, graph.target, graph.groups)[graph.target, None]
            others = torch.where(counts > 1, (sums - message) / (counts - 1).clamp_min(1), message)
            received = self.receive(torch.cat((others, graph.to_features), -1)).relu()
            neighbours = mean_by(received, graph.source, len(nodes))
        else:
            received = self.receive(torch.cat((message, graph.to_features), -1)).relu()
            neighbours = mean_by(received, graph.target, len(nodes), graph.weight)
        return nodes + self.update(torch.cat((nodes, neighbours), -1)).relu()


class SemanticActor(nn.Module):
    def __init__(self, encoder, width=64, depth=2):
        super().__init__()
        if encoder not in ("gnn", "hgnn") or min(width, depth) < 1:
            raise ValueError("Use gnn/hgnn and positive width/depth")
        self.config = {"encoder": encoder, "width": width, "depth": depth}
        self.encoder = encoder
        self.node_projection = nn.Linear(NODE_WIDTH, width)
        self.public_projection = nn.Linear(GLOBAL_WIDTH, width)
        self.relations = nn.ModuleList(RelationLayer(width) for _ in range(depth))
        self.events = nn.GRU(input_size=2 * width + EVENT_WIDTH, hidden_size=32, batch_first=True)
        self.policy = nn.Sequential(nn.Linear(4 * width + 32, 64), nn.ReLU(), nn.Linear(64, 1))

    def esp_groups(self):
        names = [name for name, _ in self.named_parameters()]
        prefixes = {
            "state": ("node_projection.", "public_projection."),
            "relations": ("relations.",),
            "action": ("events.", "policy."),
        }
        return {group: [name for name in names if name.startswith(modules)]
                for group, modules in prefixes.items()}

    def forward(self, batch):
        context = self.public_projection(batch.public).relu()
        nodes = (self.node_projection(batch.nodes) + context[batch.node_board]).relu()
        for layer in self.relations:
            nodes = layer(nodes, batch.graph, self.encoder)
        pooled = mean_by(nodes, batch.node_board, len(batch.public)) + context
        global_action = pooled[batch.candidate_board]

        def pick(location, fallback):
            return torch.where(location[..., None] >= 0, nodes[location.clamp_min(0)], fallback)

        src = pick(batch.action_from, global_action)
        dst = pick(batch.action_to, global_action)
        related = mean_by(nodes[batch.related_node], batch.related_action, len(src))
        event_src = pick(batch.event_from, global_action[:, None, :])
        event_dst = pick(batch.event_to, global_action[:, None, :])
        seq, _ = self.events(torch.cat((event_src, event_dst, batch.events), -1))
        event = seq[torch.arange(len(src), device=src.device), batch.event_lengths]
        return self.policy(torch.cat((src, dst, related, event, global_action), -1)).squeeze(-1)

    def score(self, observation):
        return self(pack([observation], self.encoder).to(next(self.parameters()).device))


def new_actor(encoder, seed, *, width=64, depth=2, device="cpu"):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return SemanticActor(encoder, width, depth).to(device)


def save_actor(actor, destination, **metadata):
    state = {name: param.detach().cpu() for name, param in actor.state_dict().items()}
    digest = state_hash(state)
    atomic_torch_save({"schema": SCHEMA, "schema_hash": SCHEMA_HASH, "config": actor.config,
                       "state": state, "weights_sha256": digest, "metadata": metadata}, destination)
    return digest


def load_actor(path, device="cpu"):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record.get("schema") != SCHEMA or record.get("schema_hash") != SCHEMA_HASH:
        raise ValueError("Incompatible semantic actor schema")
    model = new_actor(seed=0, device=device, **record["config"])
    model.load_state_dict(record["state"], strict=True)
    if state_hash(model.state_dict()) != record["weights_sha256"]:
        raise ValueError("Actor checkpoint weight hash mismatch")
    return model.eval(), record
