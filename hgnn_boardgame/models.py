"""HGNN and shared legal-candidate policy/value network.

Parameter names and shapes retain the historical Chess checkpoint contract.
Normalization and padding semantics are recorded independently of weights.
"""
import torch
from torch import nn
import torch.nn.functional as F

class HGNNLayer(nn.Module):
    def __init__(self, in_features, out_features, normalization='mean'):
        super().__init__()
        if normalization not in ('mean', 'symmetric'):
            raise ValueError('Unsupported HGNN normalization')
        self.normalization = normalization
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x, H):
        node_degree = H.sum(1).clamp(min=1.)
        edge_degree = H.sum(0).clamp(min=1.)
        if self.normalization == 'symmetric':
            scale = node_degree.rsqrt().unsqueeze(1)
            aggregated = scale * (H @ ((H.T @ (scale * x)) / edge_degree.unsqueeze(1)))
        else:
            aggregated = (H @ ((H.T @ x) / edge_degree.unsqueeze(1))) / node_degree.unsqueeze(1)
        return F.relu(self.linear(aggregated))

class EvolvableHGNNLayer(HGNNLayer):
    def __init__(self, num_nodes, num_hyperedges, in_features, out_features, normalization='mean'):
        super().__init__(in_features, out_features, normalization)
        self.use_evolved_topology = False
        self.register_buffer('incidence', (torch.rand(num_nodes, num_hyperedges) < .1).float())

    def forward(self, x, H=None, node_mask=None):
        if H is not None and not self.use_evolved_topology:
            return super().forward(x, H)
        if x.shape[0] > self.incidence.shape[0]:
            raise ValueError('More nodes than the saved evolved topology supports')
        evolved = self.incidence[:x.shape[0]]
        if node_mask is not None:
            evolved = evolved * node_mask[:, None].to(evolved.dtype)
        topology = evolved if H is None else torch.cat((H, evolved), dim=1) if self.use_evolved_topology else H
        return super().forward(x, topology)

class GeneralBoardAgent(nn.Module):
    def __init__(self, node_features_dim, hidden_dim, action_features_dim,
                 num_nodes=None, num_hyperedges=8, hgnn_depth=2,
                 policy_hidden_dims=None, value_hidden_dims=(), dnn_activation='relu',
                 hgnn_normalization='mean', node_pooling='all'):
        super().__init__()
        if hgnn_depth < 2 or node_pooling not in ('all', 'masked'):
            raise ValueError('Invalid HGNN depth or node pooling')
        policy_hidden_dims = [hidden_dim] if policy_hidden_dims is None else list(policy_hidden_dims)
        self.node_pooling = node_pooling
        self.network_config = dict(hidden_dim=hidden_dim, hgnn_depth=hgnn_depth,
            num_evolved_hyperedges=num_hyperedges, policy_hidden_dims=policy_hidden_dims,
            value_hidden_dims=list(value_hidden_dims), dnn_activation=dnn_activation,
            hgnn_normalization=hgnn_normalization, node_pooling=node_pooling)
        self.hgnn1 = (HGNNLayer(node_features_dim, hidden_dim, hgnn_normalization) if num_nodes is None else
            EvolvableHGNNLayer(num_nodes, num_hyperedges, node_features_dim, hidden_dim, hgnn_normalization))
        self.skip = nn.Linear(node_features_dim, hidden_dim)
        self.hgnn2 = HGNNLayer(hidden_dim, hidden_dim, hgnn_normalization)
        self.extra_hgnn = nn.ModuleList(HGNNLayer(hidden_dim, hidden_dim, hgnn_normalization)
                                      for _ in range(hgnn_depth - 2))
        activation = {'relu': nn.ReLU, 'tanh': nn.Tanh, 'gelu': nn.GELU}[dnn_activation]
        def mlp(width, hidden):
            layers = []
            for size in hidden:
                layers.extend([nn.Linear(width, size), activation()])
                width = size
            layers.append(nn.Linear(width, 1))
            return nn.Sequential(*layers)
        self.policy_head = mlp(3 * hidden_dim + action_features_dim, policy_hidden_dims)
        self.value_head = mlp(hidden_dim, value_hidden_dims) if value_hidden_dims else nn.Linear(hidden_dim, 1)

    def _mask(self, x, node_mask):
        if self.node_pooling == 'all' or node_mask is None:
            return torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
        if (node_mask.ndim != 1 or node_mask.shape[0] != x.shape[0] or
                node_mask.dtype != torch.bool or not bool(node_mask.any())):
            raise ValueError('node_mask must be a nonempty boolean mask over nodes')
        return node_mask.to(x.device)

    def encode(self, x, H, node_mask=None):
        mask = self._mask(x, node_mask)
        scale = mask[:, None].to(x.dtype)
        x, H = x * scale, H * scale
        first = self.hgnn1(x, H, mask) if isinstance(self.hgnn1, EvolvableHGNNLayer) else self.hgnn1(x, H)
        nodes = (first + self.skip(x)) * scale
        nodes = (nodes + self.hgnn2(nodes, H)) * scale
        for layer in self.extra_hgnn:
            nodes = (nodes + layer(nodes, H)) * scale
        return nodes

    def forward(self, x, H, candidates):
        mask = self._mask(x, candidates.get('node_mask'))
        nodes = self.encode(x, H, mask)
        global_node = (nodes.sum(0) / mask.sum()).unsqueeze(0)
        source = torch.where((candidates['source'] < 0)[:, None], global_node,
                             nodes[candidates['source'].clamp(min=0)])
        target = torch.where((candidates['target'] < 0)[:, None], global_node,
                             nodes[candidates['target'].clamp(min=0)])
        related = candidates['related'].to(nodes.dtype) * mask[None].to(nodes.dtype)
        context = related @ nodes / related.sum(1, keepdim=True).clamp(min=1)
        features = torch.cat((source, target, context, candidates['features']), dim=1)
        return self.policy_head(features).squeeze(-1), torch.tanh(self.value_head(global_node.squeeze(0)))
