"""Matched cooperative ESP and whole-network evolution on the shared actor."""

from collections import defaultdict

import torch

from hgnn_boardgame.population import weight_groups
from .learning import Collector, SAC
from .model import new_actor
from .play import ADAPTATION, BudgetExhausted, actor_move, match
from .protocol import rng, stream_seed

SCORES = {"W": 1., "D": .5, "L": 0., "C": .5}


class Evolution:
    def __init__(self, actor, encoder, settings, seed, method):
        self.reported = actor
        self.encoder = encoder
        self.settings = settings
        self.seed = seed
        self.method = method
        self.modular = method in ("esp", "sac_esp")
        self.hybrid = method.startswith("sac_")
        names = [name for name, _ in actor.named_parameters()]
        self.groups = weight_groups(actor) if self.modular else {"whole_actor": names}
        self.device = next(actor.parameters()).device
        self.teams_rng = rng(settings.split, encoder.env.id, seed, "fitness_collaborators")
        self.parents_rng = rng(settings.split, encoder.env.id, seed, "ea_parent_sampling")
        self.mutation_rng = torch.Generator().manual_seed(
            stream_seed(settings.split, encoder.env.id, seed, "ea_mutation"))
        # Perturb complete vectors before splitting so Global EA and ESP see
        # the same corresponding initial weights.
        base = self.weights(actor)
        vectors = [base] + [self.mutate(base) for _ in range(settings.population - 1)]
        self.population = {name: [{key: vector[key] for key in keys} for vector in vectors]
                           for name, keys in self.groups.items()}
        self.records = []
        self.generation = 0

    @staticmethod
    def weights(actor):
        return {name: row.detach().cpu().clone() for name, row in actor.state_dict().items()}

    def mutate(self, genome):
        result = {}
        for key, param in genome.items():
            mask = torch.rand(param.shape, generator=self.mutation_rng) < self.settings.mutation_rate
            perturbation = torch.randn(param.shape, generator=self.mutation_rng) * self.settings.mutation_sigma
            result[key] = param + perturbation * mask
        return result

    def teams(self):
        assignments = []
        seen = set()
        for _ in range(self.settings.collaborations):
            indices = list(range(self.settings.population))
            for _attempt in range(32):
                columns = [self.teams_rng.sample(indices, len(indices)) for _group in self.groups]
                combinations = list(zip(*columns, strict=True))
                if not self.modular or not seen.intersection(combinations):
                    break
            assignments.extend(combinations)
            seen.update(combinations)
        return assignments

    def build(self, team):
        state = {}
        for name, index in zip(self.groups, team, strict=True):
            state.update(self.population[name][index])
        actor = new_actor(seed=0, device=self.device, **self.reported.config)
        actor.load_state_dict(state, strict=True)
        return actor.eval()

    def evaluate(self, agents, meter, name, record):
        meter.phase = name
        meter.counts["fitness_population_stages_started"] += 1
        rows = []
        record["stages"][name] = rows
        environment = self.encoder.env
        for i, agent in enumerate(agents):
            meter.counts["policy_evaluation_blocks_started"] += 1
            block = self.generation * len(agents) + i
            games = []
            for opponent in ADAPTATION:
                for seat in (1, 2):
                    def player(position, roll, ledger):
                        return actor_move(agent, self.encoder, position, roll, ledger)

                    meter.counts["fitness_matches_started"] += 1
                    game = match(environment, self.encoder, player, opponent, seat=seat,
                                 position=environment.start(),
                                 opponent_rng=rng(self.settings.split, environment.id, self.seed,
                                                  f"fitness_{opponent}", block, seat),
                                 policy_rng=rng(self.settings.split, environment.id, self.seed,
                                                "fitness_actor", block, seat),
                                 meter=meter, settings=self.settings)
                    meter.counts["fitness_matches_finished"] += 1
                    games.append(dict(game, opponent=opponent, seat=seat))
            meter.counts["policy_evaluation_blocks"] += 1
            rows.append({"score": sum(SCORES[g["outcome"]] for g in games) / len(games),
                         "actor": i, "games": games})
        meter.counts["fitness_population_stages_completed"] += 1
        return [row["score"] for row in rows]

    def share_learned(self, teams, agents):
        genomes = defaultdict(list)
        for team, actor in zip(teams, agents, strict=True):
            vector = self.weights(actor)
            for name, index in zip(self.groups, team, strict=True):
                genomes[name, index].append(vector)
        for (name, index), collaborators in genomes.items():
            self.population[name][index] = {
                key: torch.stack([actor[key] for actor in collaborators]).mean(0)
                for key in self.groups[name]
            }

    def adapt_selected(self, agents, fitness, meter, record):
        selected = sorted(range(len(agents)), key=lambda i: (-fitness[i], i))[:self.settings.top_k]
        record["selected_for_sac"] = selected
        meter.phase = "sac_selfplay"
        for index in selected:
            actor = agents[index]
            team_step = self.generation * len(agents) + index
            seed = stream_seed(self.settings.split, self.encoder.env.id, self.seed, "sac_team", team_step)
            learner = SAC(actor, self.settings, seed)
            collector = Collector(self.encoder, learner, self.settings, seed, "sac_team", self_play=True)
            try:
                for _ in range(self.settings.rl_steps_per_team):
                    collector.step(meter)
            finally:
                key = "learning_window_stop_games" if meter.remaining else "budget_stop_games"
                collector.close_budget(meter, key)

    def credits(self, teams, fitness):
        credit = {name: [[] for _ in range(self.settings.population)] for name in self.groups}
        for team, score in zip(teams, fitness, strict=True):
            for name, index in zip(self.groups, team, strict=True):
                credit[name][index].append(score)
        for values in credit.values():
            if any(len(row) != self.settings.collaborations for row in values):
                raise RuntimeError("Unequal collaboration budget")
        return {name: [sum(scores) / len(scores) for scores in values] for name, values in credit.items()}

    def replace_population(self, credit):
        for name, scores in credit.items():
            rank = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            pool = self.population[name]
            parents = rank[:self.settings.parents]
            next_pool = [pool[index] for index in rank[:self.settings.elites]]
            while len(next_pool) < self.settings.population:
                i, j = self.parents_rng.choices(parents, k=2)
                cross = {key: torch.where(
                    torch.rand(value.shape, generator=self.mutation_rng) < self.settings.parent_a_probability,
                    value, pool[j][key]) for key, value in pool[i].items()}
                next_pool.append(self.mutate(cross))
            self.population[name] = next_pool

    def step(self, meter):
        teams = self.teams()
        agents = [self.build(team) for team in teams]
        record = {"generation": self.generation, "teams": teams, "modules": list(self.groups),
                  "distinct_teams": len(set(teams)), "stages": {}, "complete": False}
        self.records.append(record)
        if self.hybrid:
            before = self.evaluate(agents, meter, "fitness_before_rl", record)
            self.adapt_selected(agents, before, meter, record)
            self.evaluate(agents, meter, "fitness_after_rl", record)
            self.share_learned(teams, agents)
            agents = [self.build(team) for team in teams]
            stage = "fitness_after_averaging"
        else:
            stage = "fitness"
        fitness = self.evaluate(agents, meter, stage, record)
        credit = self.credits(teams, fitness)
        best = min(range(len(agents)), key=lambda i: (
            -sum(credit[name][index] for name, index in zip(self.groups, teams[i], strict=True)) / len(self.groups),
            -fitness[i], i,
        ))
        self.reported = agents[best].eval()
        self.replace_population(credit)
        record.update({"complete": True, "chosen_team": best, "credit": credit,
                       "committed_steps": meter.spent})
        self.generation += 1

    def run(self, meter):
        try:
            while meter.remaining:
                self.step(meter)
        except BudgetExhausted:
            return
