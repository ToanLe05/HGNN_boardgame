"""Trainable paper backbones and their legal-action adapters for the project study."""

import copy
import contextlib
import io

import torch
from torch import nn
from torch.nn import functional as F

from .adapters import A, N, ACTION_COLUMNS, COLUMNS, ROLES


def grid(x, c):
    rows, cols = c["shape"].tolist()
    flat = x.new_zeros(rows * cols, x.shape[1])
    return flat.index_copy(0, c["sites"], x).T.reshape(1, x.shape[1], rows, cols)


def pick(rows, ids, missing):
    return torch.where((ids >= 0)[:, None], rows[ids.clamp_min(0)], missing)


def endpoints(rows, c, placement, special):
    return pick(rows, c["source"], placement), pick(rows, c["target"], special)


def mean_adjacency(h):
    adj = h @ h.T
    adj.fill_diagonal_(0)
    adj = (adj > 0).to(h.dtype)
    return adj / adj.sum(dim=1, keepdim=True).clamp_min(1)


def output_head(width, channels=1):
    return nn.Sequential(nn.Linear(width * 3 + len(ACTION_COLUMNS), width), nn.ReLU(), nn.Linear(width, channels))


class DenseCandidatePolicy(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.placement = nn.Parameter(torch.zeros(width))
        self.special = nn.Parameter(torch.zeros(width))
        self.head = output_head(width)

    def logits(self, rows, pooled, c, *, special=None):
        start, end = endpoints(rows, c, self.placement, self.special if special is None else special)
        return self.head(torch.cat((start, end, pooled.expand_as(start), c["features"]), dim=1)).flatten()


class AlphaPolicy(DenseCandidatePolicy):
    def __init__(self, opts):
        from ..AlphaViT.upstream.nn_alphavit import Net
        from ..AlphaViT.upstream.parameters_alphavit import Parameters

        super().__init__(opts["width"])
        params = Parameters()
        params.input_channels = len(COLUMNS)
        params.emb_size, params.num_layers, params.num_heads = opts["width"], opts["depth"], opts["heads"]
        params.dim_feedforward = opts["width"] * opts["expansion"]
        params.num_value_hidden = params.num_policy_hidden = opts["width"]
        params.dropout, params.pos_size, params.patch_size = opts["dropout"], opts["position_size"], opts["patch_size"]
        self.net = Net(params)
        self.game_token = nn.Parameter(torch.zeros(1, 1, opts["width"]))
        # The upstream scalar patch readout is replaced by one score per legal move.
        del self.net.policy_head

    def forward(self, x, _h, c):
        patches = self.net.patch_embedding(grid(x, c))
        side = self.net.params.pos_size
        pos = self.net.positional_embedding.reshape(1, patches.shape[1], side, side)
        tokens = (patches + F.interpolate(pos, patches.shape[2:], mode="bilinear", align_corners=False)).flatten(2)
        tokens = tokens.transpose(1, 2)[:, c["sites"]]
        tokens = torch.cat((self.net.value_token, self.game_token, tokens, self.net.pass_token), dim=1)
        encoded = self.net.transformer_encoder(self.net.dropout(tokens))[0]
        return self.logits(encoded[2:-1], encoded[0], c, special=encoded[-1]), self.net.value_head(encoded[0]).squeeze()


class SageLayer(nn.Module):
    def __init__(self, in_width, out_width):
        super().__init__()
        self.neighbors = nn.Linear(in_width, out_width)
        self.root = nn.Linear(in_width, out_width, bias=False)

    def forward(self, x, adj):
        return F.relu(self.neighbors(adj @ x) + self.root(x))


class SageHead(DenseCandidatePolicy):
    def __init__(self, width, layers):
        super().__init__(width)
        self.graph_layers = nn.ModuleList(SageLayer(width, width) for _ in range(layers))
        self.value = nn.Sequential(nn.Linear(4 * width, width), nn.ReLU(), nn.Linear(width, 1), nn.Tanh())

    def forward(self, z, adj, c):
        for layer in self.graph_layers:
            z = layer(z, adj)
        value = self.value(torch.cat((z.sum(0), z.amax(0), z.amin(0), z.mean(0)))).squeeze()
        advantages = 2 * self.logits(z, z.mean(0), c).tanh()
        return value + advantages - advantages.mean(), value


class GraphDQN(nn.Module):
    def __init__(self, opts):
        super().__init__()
        width = opts["width"]
        dims = [len(COLUMNS)] + [width] * opts["depth"]
        self.stack = nn.ModuleList(SageLayer(left, right) for left, right in zip(dims, dims[1:]))
        self.roles = nn.ModuleList(SageHead(width, opts["head_depth"]) for _ in range(2))

    def forward(self, x, h, c):
        adj = mean_adjacency(h)
        for layer in self.stack:
            x = layer(x, adj)
        return self.roles[int(not bool(c["first"]))](x, adj, c)


class SearchlessBlock(nn.Module):
    def __init__(self, width, heads, expansion):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.attention_norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, width * expansion * 2)
        self.down = nn.Linear(width * expansion, width)
        self.mlp_norm = nn.LayerNorm(width)

    def forward(self, x):
        x = self.attention_norm(x + self.attention(x, x, x, need_weights=False)[0])
        gate, hidden = self.up(x).chunk(2, dim=-1)
        return self.mlp_norm(x + self.down(F.silu(gate) * hidden))


class Searchless(nn.Module):
    def __init__(self, opts):
        super().__init__()
        width, bins = opts["width"], opts["bins"]
        self.node = nn.Linear(len(COLUMNS), width)
        self.action = nn.Linear(len(ACTION_COLUMNS), width)
        self.start = nn.Parameter(torch.randn(1, width) * .02)
        self.positions = nn.Parameter(torch.randn(opts["max_sites"] + 2, width) * .02)
        self.blocks = nn.Sequential(*(SearchlessBlock(width, opts["heads"], opts["expansion"])
                                      for _ in range(opts["depth"])))
        self.bins = nn.Linear(width, bins)
        self.register_buffer("value_grid", (torch.arange(bins) + .5) * 2 / bins - 1)
        self.chunk = opts["candidate_chunk"]

    def forward(self, x, _h, c):
        f = c["features"]
        context = torch.cat((self.start, self.node(x)))
        if len(context) + 1 > len(self.positions):
            raise ValueError("Increase Searchless model.max_sites for this board")
        scores = []
        for action in self.action(f).split(self.chunk):
            tokens = torch.cat((context.expand(len(action), -1, -1), action[:, None, :]), dim=1)
            encoded = self.blocks(tokens + self.positions[:tokens.shape[1]])
            scores.append(self.bins(encoded[:, -1]).softmax(-1) @ self.value_grid)
        values = torch.cat(scores)
        return values, values.mean()


class PolyPolicy(DenseCandidatePolicy):
    def __init__(self, opts):
        from ..Polygames.local_runner import Architecture, GameParams, ModelParams, ShapeGame

        super().__init__(opts["width"])
        size = opts["init_grid"]
        game = GameParams(game_name="Hex13")
        game.project_shape = ShapeGame((len(COLUMNS), size, size), (opts["width"], size, size))
        params = ModelParams(model_name=Architecture.__name__, **opts["convolution"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.net = Architecture(game, params).eval()

    def forward(self, x, _h, c):
        prediction = self.net(grid(x, c))
        rows = prediction["pi_logit"][0].flatten(1).T[c["sites"]]
        return self.logits(rows, rows.mean(0), c), prediction["v"].squeeze()


class PreActivationBlock(nn.Module):
    def __init__(self, width, eps, momentum):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(width, eps=eps, momentum=momentum)
        self.conv = nn.Conv2d(width, width, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(width, eps=eps, momentum=momentum)
        self.tail = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x):
        return x + self.tail(self.bn2(self.conv(self.bn1(x).relu())).relu())


class KLENTPolicy(nn.Module):
    """PQNetV2 layers with legal-action heads in place of flattened masks."""

    def __init__(self, opts):
        super().__init__()
        width, channels = opts["width"], opts["head_channels"]
        norm = dict(eps=opts["bn_eps"], momentum=opts["bn_momentum"])
        self.body = nn.Sequential(nn.Conv2d(len(COLUMNS), width, 3, padding=1),
                                  *(PreActivationBlock(width, **norm)
                                    for _ in range(opts["depth"])),
                                  nn.BatchNorm2d(width, **norm), nn.ReLU())
        self.projections = nn.ModuleList(nn.Sequential(nn.Conv2d(width, channels, 1),
                                                      nn.BatchNorm2d(channels, **norm), nn.ReLU()) for _ in range(2))
        self.policy = DenseCandidatePolicy(channels)
        self.action_q = DenseCandidatePolicy(channels)
        self.is_critic = False

    def forward(self, x, _h, c):
        z = self.body(grid(x, c))
        rows = self.projections[int(self.is_critic)](z)[0].flatten(1).T[c["sites"]]
        head = self.action_q if self.is_critic else self.policy
        scores = head.logits(rows, rows.mean(0), c)
        return scores, scores.mean().tanh()


def global_pool(z, sites):
    selected = z.flatten(2)[:, :, sites]
    mean, maximum = selected.mean(-1), selected.amax(-1)
    return torch.cat((mean, mean * ((len(sites) ** .5 - 14) * .1), maximum), dim=1)


class KataGoResidual(nn.Module):
    def __init__(self, width, global_width):
        super().__init__()
        local = width - global_width
        self.conv = nn.Conv2d(width, local, 3, padding=1)
        self.tail = nn.Conv2d(local, width, 3, padding=1)
        self.scale = nn.Parameter(torch.ones(1, local, 1, 1))
        if global_width:
            self.global_conv = nn.Conv2d(width, global_width, 3, padding=1)
            self.global_bias = nn.Linear(3 * global_width, local)
        else:
            self.global_conv = None
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x, sites):
        z = self.conv(x.relu())
        if self.global_conv is not None:
            pooled = global_pool(self.global_conv(x.relu()).relu(), sites)
            z = z + self.global_bias(pooled)[:, :, None, None]
        return x + self.tail((self.scale * z).relu())


class KataGoPolicy(DenseCandidatePolicy):
    """b6c96-like residual and global-pooling branches adapted to the native board."""

    def __init__(self, opts):
        width, head = opts["width"], opts["head_width"]
        super().__init__(head)
        self.stem = nn.Conv2d(len(COLUMNS), width, 3, padding=1)
        self.blocks = nn.ModuleList(KataGoResidual(width, opts["global_width"] if i in opts["global_blocks"] else 0)
                                    for i in range(opts["depth"]))
        self.local = nn.Conv2d(width, head, 1)
        self.global_conv = nn.Conv2d(width, head, 1)
        self.bias = nn.Linear(3 * head, head)
        self.value = nn.Sequential(nn.Linear(3 * head, head * 2), nn.ReLU(), nn.Linear(head * 2, 1), nn.Tanh())

    def forward(self, x, _h, c):
        z = self.stem(grid(x, c))
        for layer in self.blocks:
            z = layer(z, c["sites"])
        pool = global_pool(self.global_conv(z.relu()).relu(), c["sites"])
        local = (self.local(z.relu()) + self.bias(pool)[:, :, None, None]).relu()
        rows = local[0].flatten(1).T[c["sites"]]
        return self.logits(rows, rows.mean(0), c, special=self.bias(pool)[0]), self.value(pool).squeeze()


class HyperPolicy(nn.Module):
    """Frozen RF game-level weights with a trainable SAC action-level mixture."""

    def __init__(self, opts):
        super().__init__()
        width = opts["width"]
        self.gate = nn.Sequential(nn.Linear(len(COLUMNS), width), nn.ReLU(), nn.Linear(width, 3))
        self.residual = nn.Sequential(nn.Linear(len(ACTION_COLUMNS) + 2 * len(COLUMNS), width),
                                      nn.ReLU(), nn.Linear(width, 1))
        self.value = nn.Linear(len(COLUMNS), 1)
        self.expert_scale = nn.Parameter(torch.tensor(opts["expert_scale"], dtype=torch.float32))

    def forward(self, x, _h, c):
        zeros = x.new_zeros(x.shape[-1])
        start, end = endpoints(x, c, zeros, zeros)
        f, pool = c["features"], x.mean(0)
        material = 2 * f[:, A["capture"]] + f[:, A["check"]]
        geometry = end[:, N["own_boundary"]] + end[:, N["own_neighbors"]] + end[:, N["boundary_a"]]
        position = f[:, A["wins_now"]] + 1 - (f[:, A["dst_col"]] - .5).abs() - (f[:, A["dst_row"]] - .5).abs()
        expert = torch.stack((material, geometry, position), dim=-1)
        weights = (self.gate(pool) + c["rf_prior"].clamp_min(1e-6).log()).softmax(dim=0)
        return (self.residual(torch.cat((start, end, f), dim=1)).flatten()
                + self.expert_scale * (expert @ weights)), self.value(pool).tanh().squeeze()


class DragonPolicy(nn.Module):
    def __init__(self, opts):
        from ..Dragonchess_CMAES.trainable import DragonfishActor

        super().__init__()
        self.brain = DragonfishActor()
        self.scale = float(opts["score_scale"])
        self.register_buffer("values", torch.tensor(opts["piece_values"], dtype=torch.float32))
        self.register_buffer("coefficients", torch.tensor(opts["positional_scale"], dtype=torch.float32))

    def forward(self, x, _h, c):
        # Same 14 logistic material and 11 positional coefficients. Only terms
        # with an equivalent on native boards are populated.
        zeros = x.new_zeros(x.shape[-1])
        start, end = endpoints(x, c, zeros, zeros)
        f, m = c["features"], len(start)
        first = bool(c["first"])
        own, other = ("first", "second") if first else ("second", "first")
        role_columns = lambda side: [N[f"{side}_{role}"] for role in ROLES]

        def basis(rows, side):
            return torch.cat((rows[:, N[side + "_stone"]: N[side + "_stone"] + 1], rows[:, role_columns(side)]), dim=1)

        ours, theirs = basis(x, own), basis(x, other)
        material = x.new_zeros(14)
        material[:len(self.values)] = (ours.sum(0) - theirs.sum(0)) * self.values
        after = material.expand(m, -1).clone()
        after[:, :len(self.values)] += basis(end, other) * f[:, A["capture"]:A["capture"] + 1] * self.values
        after[:, 0] += f[:, A["placement"]] + 2 * f[:, A["swap"]]
        for role in ("Q", "R", "B", "N"):
            promote = f[:, A[{"Q":"promote_queen","R":"promote_rook","B":"promote_bishop","N":"promote_knight"}[role]]]
            after[:, 1] -= promote * self.values[1]
            after[:, 1 + ROLES.index(role)] += promote * self.values[1 + ROLES.index(role)]
        after[:, 1] += f[:, A["en_passant"]] * self.values[1] * (1 - basis(end, other)[:, 1])
        center = 1 - (end[:, N["row"]] - .5).abs() - (end[:, N["column"]] - .5).abs()
        positional = torch.stack((center, f[:, A["placement"]], f[:, A["crosses_river"]],
                                  end[:, N["other_neighbors"]], end[:, N["own_neighbors"]], f[:, A["check"]],
                                  f[:, A["capture"]], end[:, N["own_boundary"]], f[:, A["castling"]],
                                  end[:, N["boundary_a"]] + end[:, N["boundary_b"]] + end[:, N["boundary_c"]]), dim=1)
        neutral = x.new_tensor([128., 0., 100., 0.]).expand(m, -1)
        z = torch.cat((after, positional * self.coefficients, neutral), dim=1)
        logits = (self.brain.score(z) / self.scale).float()
        return logits, logits.mean().tanh()

    def genes(self):
        return torch.cat((self.brain.material, self.brain.positional)).detach().cpu().numpy()

    def set_genes(self, values):
        with torch.no_grad():
            self.brain.material.copy_(torch.as_tensor(values[:14]).to(self.brain.material))
            self.brain.positional.copy_(torch.as_tensor(values[14:]).to(self.brain.positional))


class StudyActor(nn.Module):
    def __init__(self, name, game, options, critic_init_std=.001):
        super().__init__()
        self.name, self.game, self.options = name, game, copy.deepcopy(options)
        self.critic_init_std = critic_init_std
        self.network_config = dict(architecture=name, options=self.options, critic_init_std=critic_init_std,
                                   feature_columns=list(COLUMNS),
                                   action_columns=list(ACTION_COLUMNS))
        if name == "KLENT":
            self.impl = KLENTPolicy(options)
        elif name == "Go_Adversary":
            self.impl = KataGoPolicy(options)
        else:
            model = {
                "AlphaViT": AlphaPolicy, "GNN_Hex": GraphDQN, "Searchless_Chess": Searchless,
                "Polygames": PolyPolicy, "Ludii_Hyper_Agents": HyperPolicy, "Dragonchess_CMAES": DragonPolicy,
            }[name]
            self.impl = model(options)
        # Separate trainable Q calibration for lifted projections and evaluators.
        self.scale = nn.Parameter(torch.ones(()))
        self.offset = nn.Parameter(torch.zeros(()))

    def reset_sac_critic(self):
        nn.init.zeros_(self.offset)
        if self.name == "KLENT":
            self.impl.is_critic = True
            nn.init.normal_(self.impl.action_q.head[-1].weight, std=self.critic_init_std)
            nn.init.zeros_(self.impl.action_q.head[-1].bias)
        else:
            nn.init.normal_(self.scale, std=self.critic_init_std)

    def native_forward(self, x, h, candidates):
        device = self.scale.device
        x, h = x.to(device), h.to(device)
        candidates = {key: value.to(device) for key, value in candidates.items()}
        if x.numel() == 0 or not candidates["target"].numel():
            raise ValueError("Cannot score a terminal position")
        raw, state_value = self.impl(x, h, candidates)
        if raw.shape != candidates["target"].shape:
            raise ValueError("The actor must score every legal action exactly once")
        return self.scale * raw + self.offset, state_value

    def __deepcopy__(self, memo):
        # A ScriptModule may alias non-leaf parameters when copied by Python.
        with torch.random.fork_rng(devices=[]):
            result = type(self)(self.name, self.game, self.options, self.critic_init_std).to(self.scale.device)
        result.load_state_dict(self.state_dict())
        if self.name == "KLENT":
            result.impl.is_critic = self.impl.is_critic
        for new, old in zip(result.parameters(), self.parameters(), strict=True):
            new.requires_grad_(old.requires_grad)
        result.train(self.training)
        memo[id(self)] = result
        return result
