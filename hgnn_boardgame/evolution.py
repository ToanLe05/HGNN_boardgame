"""Elitist mutation/selection of HGNN incidence; separate from gradient training."""
import copy
import math
import torch
from .models import EvolvableHGNNLayer


def evolve_topology(session, fitness, generations=1, population_size=8,
                    mutation_rate=.02, seed=0):
    """fitness(candidate_agent) -> higher-is-better finite scalar.

    Evaluate on the same held-out games/seeds for every candidate. A private model
    copy keeps live weights/optimizer untouched. Includes the parent each generation;
    commits only the selected topology after every evaluation succeeds.
    """
    if generations < 1 or population_size < 2 or not 0 < mutation_rate <= 1:
        raise ValueError("Invalid evolution settings")
    if not isinstance(session.agent.hgnn1, EvolvableHGNNLayer):
        raise ValueError("Agent does not have an evolvable topology")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    parent = session.agent.hgnn1.incidence.detach().cpu().clone()
    history = []
    for _ in range(generations):
        population = [parent]
        for _ in range(population_size - 1):
            mask = torch.rand(parent.shape, generator=generator) < mutation_rate
            child = torch.where(mask, 1 - parent, parent)
            population.append(child)
        scores = []
        for topology in population:
            candidate = copy.deepcopy(session.agent).eval()
            candidate.hgnn1.use_evolved_topology = True
            candidate.hgnn1.incidence.copy_(topology.to(candidate.hgnn1.incidence.device))
            with torch.no_grad():
                score = float(fitness(candidate))
            if not math.isfinite(score):
                raise ValueError("Fitness must be finite")
            scores.append(score)
        best = max(range(len(scores)), key=scores.__getitem__)
        parent = population[best].clone()
        history.append({"fitness": scores[best], "population_fitness": scores})
    changed = (not session.agent.hgnn1.use_evolved_topology or
               not torch.equal(session.agent.hgnn1.incidence.detach().cpu(), parent))
    session.agent.hgnn1.incidence.copy_(parent.to(session.agent.hgnn1.incidence.device))
    session.agent.hgnn1.use_evolved_topology = True
    if changed:
        session.policy_version += 1
    return history
