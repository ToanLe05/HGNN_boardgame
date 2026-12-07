"""Game-independent modular ESP, parameter grouping and tournament scoring.

Evaluation is supplied by the game adapter; this module imports no game rules.
"""
import copy
from dataclasses import asdict
import hashlib
import math
import random
import torch
from torch import nn
from .storage import atomic_torch_save
from .configuration import network_config


def weight_groups(agent):
    if hasattr(agent, 'esp_groups'):
        groups = agent.esp_groups()
        if not groups or any(not members for members in groups.values()):
            raise ValueError('Custom ESP groups must be nonempty')
    else:
        groups = {'hgnn': []}
        for name, module in agent.named_modules():
            if isinstance(module, nn.Linear) and name.startswith(('policy_head', 'value_head')):
                groups[name] = [f'{name}.{p}' for p, _ in module.named_parameters(recurse=False)]
        assigned = {p for members in groups.values() for p in members}
        groups['hgnn'] = [name for name, _ in agent.named_parameters() if name not in assigned]
    flat = [p for members in groups.values() for p in members]
    if len(flat) != len(set(flat)) or set(flat) != set(dict(agent.named_parameters())):
        raise ValueError('Every learnable parameter must belong to exactly one subpopulation')
    return groups


def state_hash(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def tournament_schedule(size, games_per_agent):
    """Double round-robin cycles: exact budget and balanced colors per opponent.

One physical game contributes one observation to each of its two participants.
The incomplete final cycle uses whole matching rounds, so budgets stay equal.
"""
    if size < 2 or size % 2 or games_per_agent % 2 or games_per_agent < 2*(size-1):
        raise ValueError('Even population/budget required, with both colors against every opponent')
    ring = list(range(size))
    rounds = []
    for _ in range(size-1):
        rounds.append([(ring[i], ring[-1-i]) for i in range(size//2)])
        ring = [ring[0], ring[-1], *ring[1:-1]]
    schedule = []
    for round_index in range(games_per_agent//2):
        for a,b in rounds[round_index % len(rounds)]:
            schedule.extend([(a,b,round_index), (b,a,round_index)])
    return schedule


def fitness(alpha, accuracy, wins, games, *, draws=0, draw_score=0.):
    if (not math.isfinite(alpha) or not math.isfinite(accuracy) or
            not 0 <= alpha <= 1 or not 0 <= accuracy <= 1 or
            games < 1 or not 0 <= wins <= games or not 0 <= draws <= games - wins or
            not 0 <= draw_score <= 1):
        raise ValueError('Invalid fitness inputs')
    return alpha*accuracy + (1-alpha)*(wins + draw_score*draws)/games


class ModuleESP:
    def __init__(self, session, config=None, seed=20261106):
        self.config = config or session.config
        self.template = copy.deepcopy(session.agent).cpu().eval()
        configured = self.config.network_config()
        if not hasattr(self.template, 'native_forward'):
            configured = network_config(configured)
        if configured != self.template.network_config:
            raise ValueError('Evolution config must match the checkpoint architecture')
        self.groups = weight_groups(self.template)
        self.rng = random.Random(seed)
        self.torch_rng = torch.Generator().manual_seed(seed)
        self.generation = 0
        self.best_score = -math.inf
        self.stagnant = 0
        self.champions = {}
        parameters = dict(self.template.named_parameters())
        self.subpopulations = {}
        for group, names in self.groups.items():
            base = {name: parameters[name].detach().cpu().clone() for name in names}
            self.subpopulations[group] = [base] + [self.mutate(base) for _ in range(self.config.subpopulation_size-1)]

    def mutate(self, genome):
        child = {}
        for key, value in genome.items():
            mask = torch.rand(value.shape, generator=self.torch_rng) < self.config.evolution_mutation_rate
            noise = torch.randn(value.shape, generator=self.torch_rng)*self.config.evolution_mutation_std
            child[key] = value + mask*noise
        return child

    def assemble(self):
        teams = []
        size = self.config.subpopulation_size
        for _ in range(self.config.collaboration_trials):
            permutations = {g: self.rng.sample(range(size), size) for g in self.groups}
            for i in range(size): teams.append({g: permutation[i] for g,permutation in permutations.items()})
        agents = []
        for team in teams:
            agent = copy.deepcopy(self.template)
            state = agent.state_dict()
            for group, index in team.items(): state.update(self.subpopulations[group][index])
            agent.load_state_dict(state)
            agents.append(agent.eval().requires_grad_(False))
        return teams, agents

    def generation_step(self, evaluator, archive_path, prepare=None):
        snapshot = copy.deepcopy(self.__dict__)
        try:
            return self._generation_step(evaluator, archive_path, prepare=prepare)
        except BaseException:
            self.__dict__.clear()
            self.__dict__.update(snapshot)
            raise

    def _generation_step(self, evaluator, archive_path, prepare=None):
        if evaluator.config != self.config:
            raise ValueError('Evaluator/config mismatch')
        teams, agents = self.assemble()
        diagnostics = {}
        probe = getattr(evaluator, 'diagnose', None) if getattr(self.config, 'evolution_diagnostics', True) else None
        if probe is not None:
            diagnostics['before_training'] = probe(agents)
        initial_agents = copy.deepcopy(agents) if probe is not None and prepare is not None else None
        preparation = None
        if prepare is not None:
            # Explicit memetic extension: learn full collaborators, then inherit
            # the mean learned version of each genome within its own module.
            # Reassemble the same teams before fitness/credit assignment so the
            # evaluated phenotype matches the archived genotype exactly.
            preparation = prepare(agents, teams)
            if probe is not None:
                diagnostics['after_training'] = probe(agents, references=initial_agents)
            trained_agents = copy.deepcopy(agents) if probe is not None else None
            for group, members in self.subpopulations.items():
                for index in range(len(members)):
                    collaborators = [a for a,t in zip(agents, teams) if t[group] == index]
                    members[index] = {
                        name: torch.stack([a.state_dict()[name].detach().cpu()
                                           for a in collaborators]).mean(0)
                        for name in self.groups[group]
                    }
            for agent, team in zip(agents, teams):
                state = agent.state_dict()
                for group,index in team.items():
                    state.update(self.subpopulations[group][index])
                agent.load_state_dict(state)
                agent.eval().requires_grad_(False)
            if probe is not None:
                diagnostics['after_inheritance'] = probe(agents, references=trained_agents)
            del initial_agents, trained_agents
        hashes = [state_hash(a.state_dict()) for a in agents]
        records, games = evaluator.evaluate(agents)
        if len(records) != len(agents): raise ValueError('Incomplete population evaluation')
        fixed_opponent = getattr(evaluator, 'fixed_opponent_id', None)
        opponents_per_agent = getattr(evaluator, 'opponents_per_agent', None)
        games_per_agent = self.config.fitness_self_play_games
        # Round-robin games count for both agents. Fixed-opponent games count for one.
        participants_per_game = 2 if fixed_opponent is None else 1
        if len(games) != len(agents)*games_per_agent//participants_per_game:
            raise ValueError('Incomplete game evidence')
        for index, row in enumerate(records):
            allowed_opponents = ({str(j) for j in range(len(agents)) if j != index}
                                 if fixed_opponent is None else {fixed_opponent})
            expected_count = len(allowed_opponents) if opponents_per_agent is None else opponents_per_agent
            opponent_games = row['opponents']
            if (row['candidate'] != index or row['games'] != games_per_agent or
                    row['white_games'] != row['games']//2 or row['black_games'] != row['games']//2 or
                    row['wins']+row['draws']+row['losses'] != row['games'] or
                    len(opponent_games) != expected_count or not opponent_games.keys() <= allowed_opponents or
                    sum(opponent_games.values()) != row['games']):
                raise ValueError('Incomplete or inconsistent fitness record')
            if opponents_per_agent is not None and any(
                    count * opponents_per_agent != games_per_agent for count in opponent_games.values()):
                raise ValueError('Unequal game counts across scheduled opponents')
            expected = fitness(self.config.fitness_alpha, row['puzzle_accuracy'], row['wins'], row['games'],
                               draws=row['draws'], draw_score=getattr(self.config, 'fitness_draw_score', 0.))
            if not math.isclose(expected, row['fitness'], abs_tol=1e-12):
                raise ValueError('Fitness formula mismatch')
            if hashes[index] != state_hash(agents[index].state_dict()):
                raise ValueError('Agent changed during fitness evaluation')
        credit = {g: [[] for _ in members] for g,members in self.subpopulations.items()}
        for team,row in zip(teams, records):
            for group,index in team.items(): credit[group][index].append(row['fitness'])
        means = {g: [sum(x)/len(x) for x in values] for g,values in credit.items()}
        current_best = max(row['fitness'] for row in records)
        if current_best > self.best_score:
            self.best_score, self.stagnant = current_best, 0
        else: self.stagnant += 1
        burst = self.stagnant >= self.config.evolution_burst_patience
        evaluated_subpopulations = copy.deepcopy(self.subpopulations)
        preserved_parents = {}
        before_mutation = {}
        for group, scores in means.items():
            order = sorted(range(len(scores)), key=lambda i:(-scores[i], i))
            champion = self.champions.get(group)
            if champion is None or scores[order[0]] > champion['credit']:
                self.champions[group] = dict(credit=scores[order[0]], generation=self.generation,
                    genome=copy.deepcopy(self.subpopulations[group][order[0]]))
            if burst:
                base = self.champions[group]['genome']
                before_mutation[group] = [copy.deepcopy(base) for _ in scores]
                offspring = [copy.deepcopy(base)] + [self.mutate(base) for _ in range(len(scores)-1)]
            else:
                parents = order[:max(2, len(scores)//2)]
                offspring = [copy.deepcopy(self.subpopulations[group][order[0]])]
                before_mutation[group] = [copy.deepcopy(offspring[0])]
                while len(offspring) < len(scores):
                    a,b = self.rng.choices(parents, k=2)
                    left,right = self.subpopulations[group][a], self.subpopulations[group][b]
                    crossed = {key: torch.where(torch.rand(value.shape, generator=self.torch_rng)<.5,
                                               value, right[key]) for key,value in left.items()}
                    before_mutation[group].append(copy.deepcopy(crossed))
                    offspring.append(self.mutate(crossed))
            self.subpopulations[group] = offspring
            preserved_parents[group] = all(torch.equal(offspring[0][name],
                (self.champions[group]['genome'] if burst else evaluated_subpopulations[group][order[0]])[name])
                for name in offspring[0])
        if probe is not None:
            # Reuse the evaluated teams without sampling new teams or consuming RNG.
            crossed_agents, varied_agents = copy.deepcopy(agents), copy.deepcopy(agents)
            for cohort, genomes in ((crossed_agents, before_mutation), (varied_agents, self.subpopulations)):
                for agent, team in zip(cohort, teams):
                    state = agent.state_dict()
                    for group, index in team.items():
                        state.update(genomes[group][index])
                    agent.load_state_dict(state)
            diagnostics['after_selection_crossover'] = probe(crossed_agents, references=agents)
            diagnostics['after_mutation'] = probe(varied_agents, references=crossed_agents)
            del crossed_agents, varied_agents
        if burst: self.stagnant = 0
        external = hasattr(self.template, 'native_forward')
        use_evolved_topology = False if external else self.template.hgnn1.use_evolved_topology
        ranked = sorted(range(len(records)), key=lambda i:(-records[i]['fitness'], i))[:self.config.evolution_top_k]
        elites = [dict(rank=rank+1, candidate=i, fitness_record=records[i],
                       genotype=teams[i], state_hash=hashes[i],
                       network_config=agents[i].network_config,
                       use_evolved_topology=False if external else agents[i].hgnn1.use_evolved_topology,
                       model_state_dict=agents[i].state_dict()) for rank,i in enumerate(ranked)]
        payload = dict(schema='paper_module_esp_v1' if external else 'module_esp_v1',
            generation=self.generation, config=asdict(self.config), network_config=self.template.network_config,
            template=self.template.state_dict(), use_evolved_topology=use_evolved_topology,
            groups=self.groups, evaluated_subpopulations=evaluated_subpopulations,
            next_subpopulations=self.subpopulations, teams=teams, credits=means,
            records=records, games=games, population_hashes=hashes,
            top_agents=elites, protocol=evaluator.protocol, preparation=preparation,
            champions=self.champions, best_score=self.best_score, stagnant=self.stagnant,
            burst=burst, behavior_diagnostics=diagnostics, parent_preserved=preserved_parents,
            python_rng=self.rng.getstate(), torch_rng=self.torch_rng.get_state())
        atomic_torch_save(payload, archive_path)
        self.generation += 1
        return payload

    @classmethod
    def load(cls, path, *, config_factory, session_factory, representation_version):
        payload = torch.load(path, weights_only=True, map_location='cpu')
        if payload['schema'] != 'module_esp_v1': raise ValueError('Unsupported population schema')
        settings = dict(payload['config'])
        behavior = network_config(payload['network_config'])
        settings.update(hgnn_normalization=behavior['hgnn_normalization'], node_pooling=behavior['node_pooling'])
        config = config_factory(**settings)
        session = session_factory(config_factory(**behavior))
        session.agent.load_state_dict(payload['template'])
        session.agent.hgnn1.use_evolved_topology = payload['use_evolved_topology']
        result = cls(session, config)
        if result.groups != payload['groups'] or payload['protocol']['representation'] != representation_version:
            raise ValueError('Population parameter grouping or representation version changed')
        result.subpopulations = payload['next_subpopulations']
        result.champions = payload['champions']
        result.best_score, result.stagnant = payload['best_score'], payload['stagnant']
        result.generation = payload['generation']+1
        result.rng.setstate(payload['python_rng'])
        result.torch_rng.set_state(payload['torch_rng'])
        return result


