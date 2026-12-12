"""Engineering checks independent of the scored pilot/final seed streams."""

from collections import Counter
from dataclasses import replace
import random

import torch

from hgnn_boardgame.models import HGNNLayer
from hgnn_boardgame.population import state_hash
from .baseline import HexPolicy
from .encoding import Encoder
from .learning import Collector, SAC
from .ludii import Suite
from .model import load_actor, new_actor, save_actor
from .play import Meter
from .protocol import ENCODERS, read_protocol, settings_for


def permute_nodes(obs, indices):
    renumber = {old: new for new, old in enumerate(indices)}

    def node(i):
        return renumber[i] if i >= 0 else -1

    def groups(relations):
        return tuple(replace(relation, members=tuple(sorted((node(i), role) for i, role in relation.members)))
                     for relation in relations)

    def move(candidate):
        events = tuple(replace(event, source=node(event.source), target=node(event.target))
                       for event in candidate.events)
        return replace(candidate, source=node(candidate.source), target=node(candidate.target),
                       related=tuple(sorted(node(i) for i in candidate.related)), events=events)

    return replace(obs, nodes=obs.nodes[indices], static=groups(obs.static), dynamic=groups(obs.dynamic),
                   candidates=tuple(map(move, obs.candidates)))


@torch.no_grad()
def verify_observation(actor, encoder, position, randomizer):
    obs, decisions = encoder.encode(position)
    keys = [move.key for move in decisions]
    if len(keys) != len(set(keys)) or len(keys) != len(position.raw_moves()):
        raise AssertionError("Move keys do not cover each entry in Ludii's legal list")
    values = actor.score(obs).cpu()
    if len(values) != len(keys) or not torch.isfinite(values).all():
        raise AssertionError("Every legal decision must receive one finite score")

    def check(variant):
        inverse = {candidate.key: i for i, candidate in enumerate(variant.candidates)}
        aligned = actor.score(variant).cpu()[[inverse[key] for key in keys]]
        torch.testing.assert_close(aligned, values, rtol=0., atol=1e-5)
        return (aligned - values).abs().max().item()

    reversed_obs, _ = encoder.encode(position, reversed(decisions))
    action_list = randomizer.sample(list(obs.candidates), len(obs.candidates))
    mixed = replace(obs, candidates=tuple(action_list))
    node_order = randomizer.sample(range(len(obs.nodes)), len(obs.nodes))
    return {"candidates": len(keys), "nodes": len(obs.nodes), "reverse_error": check(reversed_obs),
            "random_order_error": check(mixed), "vertex_permutation_error": check(permute_nodes(obs, node_order)),
            "tokens": dict(Counter(event.kind for cand in obs.candidates for event in cand.events))}


def hex_transfer(root, output, *, steps=128, seed=1729, jvm=None, device="cpu"):
    protocol, digest = read_protocol(root)
    settings = settings_for(protocol, root, "smoke")
    if steps < max(settings.warmup, settings.batch_size, settings.update_every):
        raise ValueError("Hex transfer verification requires at least one gradient update")
    suite = Suite(root, output / "java", protocol, jvm)
    source, target = (Encoder(suite.environment(name)) for name in ("hex7", "hex9"))
    result = {"protocol_sha256": digest, "source": "hex7", "target": "hex9",
              "source_steps_each": steps, "absolute_tolerance": 1e-5, "representations": {}}
    for arch in ENCODERS:
        model = new_actor(arch, seed, device=device)
        start_hash = state_hash(model.state_dict())
        meter = Meter(steps, phase="engineering_selfplay")
        learner = SAC(model, settings, seed)
        collector = Collector(source, learner, settings, seed, "engineering_hex", self_play=True)
        for _ in range(steps):
            collector.step(meter)
        collector.close_budget(meter)
        path = output / f"{arch}_hex7_actor.pt"
        state_id = save_actor(model, path, source_game="hex7", steps=steps, profile="engineering")
        if state_id == start_hash or not meter.counts["actor_updates"]:
            raise AssertionError("Verification requires a fitted checkpoint")
        actor, record = load_actor(path, device)
        actor.requires_grad_(False)
        if not all(torch.equal(value, actor.state_dict()[name]) for name, value in model.state_dict().items()):
            raise AssertionError("Checkpoint reload changed weights")

        positions = []
        randomizer = random.Random(seed)
        root_position = target.env.start()
        positions.append(("initial", root_position.copy()))
        root_position.apply(root_position.raw_moves()[0])
        positions.append(("swap_legal", root_position.copy()))
        swap = next(move for move in root_position.raw_moves() if move.isSwap())
        before = root_position.seat
        root_position.apply(swap)
        if root_position.context.state().playerToAgent(1) != 2 or before == root_position.seat:
            raise AssertionError("Unexpected Hex player-to-seat mapping after swap")
        positions.append(("after_swap", root_position.copy()))
        for index in range(1, 17):
            root_position.apply(randomizer.choice(root_position.raw_moves()))
            if root_position.terminal:
                break
            if index % 2 == 0:
                positions.append((f"continuation_{index}", root_position.copy()))
        evidence = [dict(verify_observation(actor, target, pos, randomizer), stage=label)
                    for label, pos in positions]
        if state_hash(actor.state_dict()) != state_id or state_id != record["weights_sha256"]:
            raise AssertionError("Scoring the target changed the actor")
        result["representations"][arch] = {
            "checkpoint": path.name, "trained_weights_sha256": state_id, "initial_weights_sha256": start_hash,
            "target_weights_sha256": state_hash(actor.state_dict()), "all_state_tensors_bitwise_equal": True,
            "source_initial_candidates": len(source.env.start().raw_moves()),
            "source_nodes": len(source.geometry.slots), "training": dict(meter.counts),
            "target_legal_decisions_scored": sum(row["candidates"] for row in evidence), "positions": evidence,
            "max_reverse_error": max(row["reverse_error"] for row in evidence),
            "max_vertex_error": max(row["vertex_permutation_error"] for row in evidence),
        }
    return result


@torch.no_grad()
def linear_control(geometry):
    """Check equivalence to a weighted pairwise propagation for fixed groups."""
    hyperedges = [g for g in geometry.groups if g.kind == "line"]
    incidence = torch.zeros((len(geometry.slots), len(hyperedges)), dtype=torch.float64)
    for column, relation in enumerate(hyperedges):
        incidence[[node for node, _ in relation.members], column] = 1
    rng = torch.Generator().manual_seed(1729)
    features = torch.randn((len(geometry.slots), 6), generator=rng, dtype=torch.float64)
    d_v = incidence.sum(1).clamp_min(1)
    d_e = incidence.sum(0).clamp_min(1)
    base = (incidence / d_e[None, :]) @ incidence.T
    error = {}
    for normalization in ("mean", "symmetric"):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1729)
            layer = HGNNLayer(6, 7, normalization).double()
        if normalization == "mean":
            paired = base / d_v[:, None]
        else:
            paired = base * d_v.rsqrt()[:, None] * d_v.rsqrt()[None, :]
        actual = layer(features, incidence)
        expected = layer.linear(paired @ features).relu()
        torch.testing.assert_close(actual, expected, rtol=0., atol=1e-10)
        error[normalization] = (actual - expected).abs().max().item()
    return error

def preflight(root, output, *, jvm=None, device="cpu"):
    protocol, digest = read_protocol(root)
    suite = Suite(root, output / "java", protocol, jvm)
    actors = [new_actor(name, 1729, device=device) for name in ENCODERS]
    counts = {actor.encoder: sum(p.numel() for p in actor.parameters()) for actor in actors}
    if abs(counts["hgnn"] - counts["gnn"]) / counts["gnn"] > .05:
        raise AssertionError("Encoder parameter budgets differ by more than 5%")
    rows = {}
    for name in suite.specs:
        env = suite.environment(name)
        encoder = Encoder(env)
        position = env.start()
        nl = len(position.raw_moves())
        expected = env.spec.get("legal_moves_at_start_checked")
        if expected is not None and nl != expected:
            raise AssertionError(f"Unexpected start actions in {name}")
        sample = {actor.encoder: verify_observation(actor, encoder, position, random.Random(1729))
                  for actor in actors}
        provenance = encoder.geometry.provenance()
        rows[name] = {"nodes": len(encoder.geometry.slots), "initial_legal_moves": nl,
                      "relations": provenance, "permutation_checks": sample}
    for name, n in (("score_four", 76), ("qubic_standard76", 76), ("qubic_ludii56", 56)):
        if rows[name]["relations"]["line"]["groups"] != n:
            raise AssertionError(f"Incorrect winning-relation construction: {name}")
        rows[name]["linear_weighted_pairwise_error"] = linear_control(Encoder(suite.environment(name)).geometry)

    # Check primitive effects that are absent from some root positions.
    special = {}
    for name, token in (("score_four", "add"), ("reversi6", "pass"), ("english_draughts", "continue_turn")):
        encoder = Encoder(suite.environment(name))
        found = False
        randomizer = random.Random(1827)
        for _ in range(12):
            position = encoder.env.start()
            for _ply in range(180):
                if position.terminal:
                    break
                obs, decisions = encoder.encode(position)
                for candidate, decision in zip(obs.candidates, decisions, strict=True):
                    if token not in {event.kind for event in candidate.events}:
                        continue
                    if name == "score_four" and not (candidate.target >= 0 and
                            encoder.geometry.slots[candidate.target][1] > 0):
                        continue
                    if name == "english_draughts":
                        following = position.copy()
                        following.apply(decision.move)
                        if following.terminal or following.seat != position.seat:
                            continue
                        next_obs, _ = encoder.encode(following)
                        if not bool(next_obs.public[-4]):
                            raise AssertionError("Continued capture must keep the same actor seat")
                    special[name] = dict(verify_observation(actors[0], encoder, position, randomizer),
                                         steps=position.steps, token=token)
                    found = True
                    break
                if found:
                    break
                position.apply(randomizer.choice(decisions).move)
            if found:
                break
        if not found:
            raise AssertionError(f"Could not exercise {token} on {name}")

    baseline = HexPolicy(suite.environment("hex7"), 1729, device)
    mapped, channels = baseline.transfer(suite.environment("hex9"), 1729, zero_shot=True)
    position = mapped.env.start()
    meter = Meter()
    logits, _ = mapped.predict(position, position.raw_moves(), meter)
    if len(logits) != rows["hex9"]["initial_legal_moves"] or not torch.isfinite(logits).all():
        raise AssertionError("Polygames channel transfer dropped legal moves")
    final_policy, final_mapping = baseline.transfer(suite.environment("hex11"), 1729, zero_shot=True)
    final_pos = final_policy.env.start()
    final_scores, _ = final_policy.predict(final_pos, final_pos.raw_moves(), meter)
    if len(final_scores) != rows["hex11"]["initial_legal_moves"] or not torch.isfinite(final_scores).all():
        raise AssertionError("Polygames channel transfer could not score Hex 11")
    return {"protocol_sha256": digest, "games": rows, "actor_parameters": counts,
            "special_move_checks": special, "soemers_hex_channel_map": channels,
            "soemers_hex11_channel_map": final_mapping}
