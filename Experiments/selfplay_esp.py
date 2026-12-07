"""Self-play SAC and modular ESP for each native two-player board game."""
import argparse
import copy
from dataclasses import asdict, dataclass
from datetime import datetime
from fractions import Fraction
import json
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace

import torch

from hgnn_boardgame.metrics import match_summary
from hgnn_boardgame.population import ModuleESP, fitness, state_hash
from hgnn_boardgame.replay_choice import pick_replay_action
from hgnn_boardgame.replay_timing import summarize_move_decisions
from .adapters import Adapter, module
from .config import PROJECT, SELFPLAY_ESP_GAMES, configuration, merge
from .learning import learner, play
from .reporting import write_json
from .runner import matches
from .swiss import SwissPairing, swiss_settings
from .universal import GameView, current_schema, load_core, make_core, native_to_core, save_core

BASELINES = PROJECT / 'Baseline_Model' / 'FixedOpponents'
BASELINE_RUN = BASELINES / 'runs' / 'round_robin_20261124'
DEFAULT_BOARD_OPTIONS = {
    'Go': {'size': 19, 'komi': 7.5},
    'GameOfY': {'size': 11},
    'Havannah': {'size': 8},
    'Hex': {'size': 13},
    'Othello': {'size': 6},
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def baseline_catalog():
    chosen = read_json(BASELINE_RUN / 'selected_baselines.json')
    protocol = read_json(BASELINE_RUN / 'protocol.json')
    if chosen['roster_sha256'] != protocol['roster_sha256']:
        raise ValueError('The selected baseline and its tournament use different rosters')
    return chosen['baselines'], protocol['tracks']


def settings(game, overrides=None, config_path=None, *, cycles=2):
    path = Path(config_path) if config_path is not None else PROJECT / game / 'pipeline_config.json'
    if config_path is not None or path.is_file():
        source = read_json(path)
    else:
        source = {}
    user = copy.deepcopy(overrides or {})
    if source.pop('game', game) != game or user.pop('game', game) != game:
        raise ValueError('Config belongs to another game')
    source = merge(configuration(game), dict(source, game=game))
    cfg = configuration(game, merge(source, user))
    if not cfg['board']:
        cfg['board'] = DEFAULT_BOARD_OPTIONS.get(game, {}).copy()
    cfg['supervised']['enabled'] = False
    cfg['self_play']['enabled'] = True
    cfg['evolution'].update(enabled=True, generations=cycles,
                            fitness_policy_weight=0., fitness_value_weight=0.,
                            fitness_score_weight=1., draw_score=0.)
    return configuration(game, cfg)


@dataclass
class ESPSettings:
    network: dict
    subpopulation_size: int
    collaboration_trials: int
    evolution_top_k: int
    fitness_self_play_games: int
    evolution_mutation_rate: float
    evolution_mutation_std: float
    evolution_burst_patience: int
    fitness_alpha: float = 0.
    evolution_diagnostics: bool = False
    fitness_draw_score: float = 0.

    def network_config(self):
        return self.network


def make_esp_settings(cfg, core, trials, swiss):
    options = cfg['evolution']
    size = options['population_size']
    if type(trials) is not int or trials < 2 or size % trials or size // trials < 2 or size % 2:
        raise ValueError('Use an even population divisible by collaboration_trials, with at least two genomes per module')
    return ESPSettings(core.network_config, size // trials, trials, options['elite_count'],
                       swiss.games_per_agent, options['mutation_rate'],
                       options['mutation_sigma'], options['stagnation_patience'],
                       fitness_draw_score=swiss.draw_score)


def opening(adapter, plies, seed):
    rng = random.Random(seed)
    for _ in range(32):
        board = adapter.board()
        moves = []
        for _ in range(plies):
            move = rng.choice(adapter.legal_names(board))
            adapter.push(board, move)
            moves.append(move)
            if adapter.outcome(board) is not None:
                break
        if adapter.outcome(board) is None:
            return adapter.snapshot(board), moves
    raise ValueError('Could not generate a nonterminal opening at this length')


def paired_matches(adapter, left, right, seed, *, max_plies, temperature,
                   opening_plies, stage, attempts=3):
    """Replace truncated pairs with a new opening, retaining balanced evidence."""
    for attempt in range(attempts):
        chosen_seed = seed + attempt * 1_000_003
        start, _ = opening(adapter, opening_plies, chosen_seed)
        games = [play(adapter, p1, p2, max_plies=max_plies, temperature=temperature,
                      seed=chosen_seed, board=start) for p1, p2 in ((left, right), (right, left))]
        if all(game['finished'] for game in games):
            return games, attempt
    raise RuntimeError(f'{stage}: {attempts} opening pair(s) exceeded max_plies={max_plies}. '
                       'Raise the corresponding limit.')


class SwissFitness:
    """Evaluate one population with fresh Swiss standings at each training stage."""

    def __init__(self, adapter, cfg, esp, options):
        self.adapter = adapter
        self.config = esp
        self.options = options
        self.opponents_per_agent = options.rounds
        self.pairing = SwissPairing(cfg['evolution']['population_size'], options.rounds, options.seed)
        self.pairing_draw_points = Fraction(str(options.pairing_draw_score))
        if hasattr(adapter, 'representation_info'):
            representation, feature_schema = adapter.representation_info
        else:
            schema = current_schema(adapter.game == 'Othello')
            representation = schema['native_versions'][adapter.game]
            feature_schema = schema['bridge_sha256']
        self.protocol = dict(system='swiss', game=adapter.game, board=cfg['board'],
                             representation=representation, feature_schema=feature_schema,
                             fitness='(wins + draw_score * draws) / completed games',
                             games_per_agent=options.games_per_agent,
                             seed_order=self.pairing.seed_order.copy(),
                             pairing='minimize score gaps while reserving the remaining rounds without rematches',
                             seats=['first', 'second'], opening_seed_rule='seed + round_index * (games_per_pair // 2) + opening_index',
                             truncation_policy='retry both seats on a new opening, then reject the generation',
                             **asdict(options))

    def evaluate(self, agents, *, stage='after_averaging'):
        opts = self.options
        pairing = copy.deepcopy(self.pairing)
        if len(agents) != len(pairing.seed_order):
            raise ValueError('Swiss population size changed')
        records = [dict(candidate=i, puzzle_accuracy=0., state_hash=state_hash(agent.state_dict()),
                        wins=0, draws=0, losses=0, games=0, white_games=0, black_games=0,
                        opponents={}, round_opponents=[]) for i, agent in enumerate(agents)]
        games = []
        openings_per_round = opts.games_per_pair // 2
        draw_points = self.pairing_draw_points
        for round_index in range(opts.rounds):
            points = [row['wins'] * draw_points.denominator + row['draws'] * draw_points.numerator
                      for row in records]
            for left, right in pairing.next_round(points):
                for candidate, opponent in ((left, right), (right, left)):
                    records[candidate]['round_opponents'].append(opponent)
                    records[candidate]['opponents'][str(opponent)] = opts.games_per_pair
                for opening_index in range(openings_per_round):
                    seed = opts.seed + round_index * openings_per_round + opening_index
                    stage_name = f'{self.adapter.game} Swiss {stage}, round {round_index + 1}, agents {left}/{right}'
                    pair_games, retries = paired_matches(
                        self.adapter, agents[left], agents[right], seed,
                        max_plies=opts.max_plies, temperature=opts.temperature,
                        opening_plies=opts.opening_plies, stage=stage_name, attempts=opts.pair_attempts)
                    for game, (first, second) in zip(pair_games, ((left, right), (right, left))):
                        for candidate, seat in ((first, True), (second, False)):
                            row = records[candidate]
                            row['games'] += 1
                            row['white_games' if seat else 'black_games'] += 1
                            winner = game['winner']
                            row['draws' if winner is None else 'wins' if winner == seat else 'losses'] += 1
                        evidence = {key: value for key, value in game.items()
                                    if key not in ('rows', 'elapsed_seconds')}
                        games.append(dict(swiss_round=round_index + 1, player_1=first, player_2=second,
                                          discarded_pairs_before=retries, **evidence))
            print(f'[{self.adapter.game}] Swiss {stage}, round {round_index + 1}/{opts.rounds}: '
                  f'{len(games)} completed games so far.', flush=True)

        for agent, row in zip(agents, records):
            if state_hash(agent.state_dict()) != row['state_hash']:
                raise ValueError(f'{stage}: candidate {row["candidate"]} changed during fitness evaluation')
            row['swiss_points'] = row['wins'] + opts.pairing_draw_score * row['draws']
            row['fitness'] = fitness(0., 0., row['wins'], row['games'],
                                     draws=row['draws'], draw_score=opts.draw_score)
        return records, games


def train_selected(agents, selected, adapter, cfg, cycle, opening_plies, *, replay_dir=None):
    options = cfg['self_play']
    unselected = [i for i in range(len(agents)) if i not in selected]
    pairs = [(a, b) for n, a in enumerate(selected) for b in selected[n+1:]]
    if not pairs:
        pairs = [(selected[0], unselected[0])]
    readers = {}
    for i in selected:
        seed = cfg['seed'] + cycle * 100_019 + i
        torch.manual_seed(seed)
        readers[i] = learner(agents[i].to(cfg['device']), adapter, dict(cfg, seed=seed))
    log = []
    for round_no in range(options['rounds_per_generation']):
        frozen = {i: copy.deepcopy(agents[i]).eval().requires_grad_(False)
                  for i in {i for pair in pairs for i in pair}}
        training = {i: [] for i in selected}
        evidence = []
        for pair_index, (a, b) in enumerate(pairs):
            for repetition in range(options['games_per_pair'] // 2):
                seed = (cfg['seed'] + cycle * 100_019 + round_no * 7919 +
                        pair_index * options['games_per_pair'] + repetition)
                games, retries = paired_matches(
                    adapter, frozen[a], frozen[b], seed,
                    max_plies=options['max_plies'], temperature=options['temperature'],
                    opening_plies=opening_plies, stage='SAC self-play')
                for game, (p1, p2) in zip(games, ((a, b), (b, a))):
                    for index, seat in [(p1, True), (p2, False)]:
                        if index in training and game['rows'][seat]:
                            training[index].append((game, seat))
                    evidence.append(dict(player_1=p1, player_2=p2, discarded_pairs_before=retries,
                                         **{k: v for k, v in game.items() if k != 'rows'}))
        updates = []
        for index in selected:
            l = readers[index]
            for game, seat in training[index]:
                l.record_collection(game)
            # The opponent pool stays frozen during collection. Start a new
            # replay each round so old opponent versions do not accumulate.
            l.buffer.rows.clear()
            for game, seat in training[index]:
                l.buffer.add_episode(game['rows'][seat])
                l.session.completed_games += 1
            metrics = l.train_updates(options['updates_per_round'], options['batch_size'])
            if not metrics['actor_budget_met'] or metrics['performed_actor_updates'] < 1:
                raise RuntimeError(f'Agent {index} lacked enough usable replay for an actor update')
            update = dict(candidate=index, **metrics)
            if replay_dir is not None:
                path = replay_dir / f'round_{round_no + 1:02d}' / f'agent_{index:02d}_replay.json.gz'
                l.buffer.save(path)
                update['replay'] = path.relative_to(replay_dir.parent).as_posix()
            updates.append(update)
        log.append(dict(round=round_no+1, games=len(evidence),
                        evidence=evidence if cfg['report']['save_games'] else [], updates=updates))
    for index in selected:
        agents[index].cpu().eval().requires_grad_(False)
    return log


def actor_from_path(game, path, device='cpu'):
    path = Path(path).resolve()
    payload = torch.load(path, weights_only=True, map_location='cpu')
    if payload.get('schema') == 'board_suite_core_v1':
        core, metadata = load_core(path, device)
        origins = [metadata[k] for k in ('game', 'source_game') if metadata.get(k)]
        if any(origin != game for origin in origins):
            raise ValueError(f'{path} belongs to {origins}, expected {game}')
        return core, metadata
    return native_to_core(game, path, device)


def inspect_environment(game, adapter, core):
    board = adapter.board()
    encoded = adapter.observe_board(board)
    view = GameView(core, game)
    with torch.no_grad():
        logits, value = view(encoded['state'], encoded['H'], encoded['candidates'])
    move, _ = pick_replay_action(logits, encoded['moves'], 0.)
    if move not in adapter.legal_names(board):
        raise ValueError('Actor selected an illegal action')
    if hasattr(adapter, 'representation_info'):
        adapter.push(board, move)
        after = adapter.observe_board(board)
    else:
        env = getattr(module(game, 'environment'), game + 'Environment')(board)
        if game == 'Chess':
            import chess
            move_for_env = chess.Move.from_uci(move)
        else:
            move_for_env = move
        env.step(move_for_env)
        after = adapter.observe_board(env.board)
    return dict(state=list(encoded['state'].shape), hypergraph=list(encoded['H'].shape),
                candidates=len(encoded['moves']), logits=list(logits.shape),
                value=float(value.item()), action=move, next_state=list(after['state'].shape),
                next_candidates=len(after['moves']))


def run_game(game, overrides=None, *, config_path=None, output=None, cycles=2,
             collaboration_trials=2, opening_plies=2, swiss_fitness=None):
    if type(opening_plies) is not int or opening_plies < 0:
        raise ValueError('opening_plies must be a nonnegative integer')
    cfg = settings(game, overrides, config_path, cycles=cycles)
    torch.set_num_threads(cfg['threads'])
    torch.manual_seed(cfg['seed'])
    adapter = Adapter(game, cfg['board'], cfg['data']['encoding_cache_size'])
    if cfg['initial_checkpoint']:
        core, meta = actor_from_path(game, cfg['initial_checkpoint'])
        if 'board' in meta and meta['board'] != cfg['board']:
            raise ValueError('Initial checkpoint uses different board options')
    else:
        core = make_core(cfg['network'], game=game)
    return train_core(core, adapter, cfg, output=output, collaboration_trials=collaboration_trials,
                      opening_plies=opening_plies, swiss_fitness=swiss_fitness)


def train_core(core, adapter, cfg, *, output=None, collaboration_trials=2, opening_plies=2,
               swiss_fitness=None, save_actor=save_core):
    """Train an initialized actor with the shared Swiss, SAC and ESP schedule."""
    if type(opening_plies) is not int or opening_plies < 0:
        raise ValueError('opening_plies must be a nonnegative integer')
    cfg = copy.deepcopy(cfg)
    game = adapter.game
    cycles = cfg['evolution']['generations']
    swiss = swiss_settings(cfg, swiss_fitness, opening_plies=opening_plies)
    cfg['evolution'].update(fitness_games_per_pair=swiss.games_per_pair, fitness_max_plies=swiss.max_plies,
                            fitness_temperature=swiss.temperature, draw_score=swiss.draw_score)
    esp = make_esp_settings(cfg, core, collaboration_trials, swiss)
    search = ModuleESP(SimpleNamespace(agent=core, config=esp), seed=cfg['seed'])
    evaluator = SwissFitness(adapter, cfg, esp, swiss)
    demo = inspect_environment(game, adapter, core)
    destination = output or cfg['output']
    if destination is None:
        destination = PROJECT / 'outputs' / 'selfplay_esp' / game / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder = Path(destination).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'protocol.json').open('x', encoding='utf-8') as stream:
        json.dump(dict(config=cfg, tournament=evaluator.protocol, collaboration_trials=collaboration_trials,
                       representation_demo=demo, modules=search.groups,
                       inheritance='mean learned weights per genome before fitness and ESP',
                       supervised=False, architecture=getattr(core, 'architecture', 'HGNN')), stream, indent=2)
    print(f'[{game}] X={demo["state"]} H={demo["hypergraph"]}; legal move {demo["action"]}.', flush=True)
    history = []
    train_log_path = folder / 'train_log.json'
    train_log = dict(game=game, board=cfg['board'], evaluation=evaluator.protocol, generations=[])
    for cycle in range(1, cycles+1):
        print(f'[{game}] Cycle {cycle}/{cycles}: population={cfg["evolution"]["population_size"]}.', flush=True)
        stage = folder / f'generation_{cycle:02d}'
        stage.mkdir()

        def train(agents, _teams):
            before, selection_games = evaluator.evaluate(agents, stage='before_sac')
            ranked = sorted(before, key=lambda row: (-row['fitness'], row['candidate']))
            selected = [r['candidate'] for r in ranked[:esp.evolution_top_k]]
            print(f'[{game}] Selected for SAC: {selected}.', flush=True)
            replay_dir = stage / 'replay' if cfg['report']['save_replay'] else None
            log = train_selected(agents, selected, adapter, cfg, cycle, opening_plies,
                                 replay_dir=replay_dir)
            after_sac, after_sac_games = evaluator.evaluate(agents, stage='after_sac')
            save_games = cfg['report']['save_games']
            return dict(before=before, selected=selected, self_play=log, after_sac=after_sac,
                        selection_games=selection_games if save_games else [],
                        after_sac_games=after_sac_games if save_games else [])

        payload = search.generation_step(evaluator, stage / 'population.pt', prepare=train)
        elites = []
        for row in payload['top_agents']:
            actor = copy.deepcopy(core)
            actor.load_state_dict(row['model_state_dict'])
            path = stage / f'elite_{row["rank"]:02d}.pt'
            save_actor(actor, path, game=game, board=cfg['board'], rank=row['rank'], generation=cycle,
                      fitness=row['fitness_record']['fitness'], state_hash=row['state_hash'])
            elites.append(dict(rank=row['rank'], candidate=row['candidate'],
                               fitness=row['fitness_record']['fitness'], checkpoint=path.name,
                               state_hash=row['state_hash']))
        training = payload['preparation']
        stage_fitness = dict(before_sac=training['before'], after_sac=training['after_sac'],
                             after_averaging=payload['records'])
        best_by_stage = {phase: max(row['fitness'] for row in records)
                         for phase, records in stage_fitness.items()}
        summary = dict(generation=cycle, population=len(payload['teams']), games=len(payload['games']),
                       retained=elites, discarded=len(payload['teams']) - len(elites),
                       fitness=payload['records'], module_credit=payload['credits'],
                       parents_preserved=payload['parent_preserved'], training=training)
        write_json(stage / 'report.json', summary)
        train_log['generations'].append(dict(generation=cycle, selected_for_sac=training['selected'],
                                             best_fitness=best_by_stage, fitness=stage_fitness))
        write_json(train_log_path, train_log)
        history.append(dict(generation=cycle, report=str(stage / 'report.json'),
                            population=summary['population'], kept=len(elites),
                            discarded=summary['discarded'], best_fitness=elites[0]['fitness'],
                            best_fitness_before_sac=best_by_stage['before_sac'],
                            best_fitness_after_sac=best_by_stage['after_sac']))
        write_json(folder / 'report.json', dict(game=game, board=cfg['board'],
                                               train_log=train_log_path.name, generations=history))
        scores = ', '.join(f'{phase}={score:.4f}' for phase, score in best_by_stage.items())
        print(f'[{game}] Cycle {cycle}: retained {len(elites)}, dropped {summary["discarded"]}. '
              f'Best fitness {scores}.', flush=True)
    return dict(game=game, output=str(folder), train_log=str(train_log_path), generations=history)


def resolve_actor(path, rank=1):
    """Resolve a checkpoint, a generation folder, or a complete run folder."""
    if type(rank) is not int or rank < 1:
        raise ValueError('Rank must be a positive integer')
    path = Path(path).resolve()
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(path)
    if (path / 'protocol.json').is_file() and any(path.glob('generation_*')):
        completed = sorted(
            (p for p in path.glob('generation_*') if
             re.fullmatch(r'generation_\d+', p.name) and (p / 'report.json').is_file()),
            key=lambda p: int(p.name.split('_')[-1]))
        if not completed:
            raise FileNotFoundError(f'No completed generations in {path}')
        path = completed[-1]
    direct = path / f'elite_{rank:02d}.pt'
    if direct.is_file():
        return direct
    previous = []
    for candidate in path.glob('elite_g*.pt'):
        match = re.fullmatch(r'elite_g(\d+)_(\d+)\.pt', candidate.name)
        if match and int(match[2]) == rank:
            previous.append((int(match[1]), candidate))
    if previous:
        return max(previous)[1]
    raise FileNotFoundError(f'Elite rank {rank} was not found in {path}')


def fixed_spec(game, board, baseline_id=None, overrides=None):
    chosen, tracks = baseline_catalog()
    variant = board.get('variant', 'standard76')
    track = 'Qubic:ludii56' if game == 'Qubic' and variant == 'ludii56' else game
    profile = tracks[track]
    spec = chosen[track] if baseline_id is None else next(
        (x for x in profile['opponents'] if x['id'] == baseline_id), None)
    if spec is None:
        raise ValueError(f'Unknown baseline {baseline_id!r} for {track}')
    return track, dict(spec, **(overrides or {})), profile


def fixed_matches(adapter, core, spec, profile, options, starts, *, verbose=True):
    """Play an HGNN against one of the existing tournament adapters."""
    # Load the bridge and any Java or binary dependencies only for roster matches.
    from importlib import import_module
    sys.path.insert(0, str(BASELINES))
    try:
        build_opponent = import_module('opponents').build_opponent
        rows = []
        view = GameView(core, adapter.game).eval()
        for index in range(options['games_per_baseline']):
            seat = index % 2 == 0
            seed = options['seed'] + index // 2
            start, prefix = starts[(index // 2) % len(starts)]
            board = adapter.restore(start)
            history = list(prefix)
            generator = torch.Generator().manual_seed(seed)
            opponent = build_opponent(adapter.game, spec, profile, seed)
            try:
                opponent.start(2 if seat else 1)
                moves, decision_times = [], []
                for _ in range(options['max_plies']):
                    if adapter.outcome(board) is not None:
                        break
                    decision_started = time.perf_counter()
                    names = adapter.legal_names(board)
                    if bool(board.turn) == seat:
                        o = adapter.observe_board(board)
                        with torch.no_grad():
                            logits, _ = view(o['state'], o['H'], o['candidates'])
                        move, _ = pick_replay_action(logits, o['moves'], options['temperature'], generator)
                    else:
                        move = opponent.select(board, history, tuple(names))
                    decision_seconds = time.perf_counter() - decision_started
                    if move not in names:
                        raise ValueError(f'{spec["id"]} match returned illegal action {move!r} at ply {len(history)}')
                    adapter.push(board, move)
                    moves.append(move)
                    decision_times.append(decision_seconds)
                    history.append(move)
                outcome = adapter.outcome(board)
                reward = None if outcome is None else (
                    0 if outcome.winner is None else 1 if outcome.winner == seat else -1)
                rows.append(dict(reward=reward, seat=seat, opponent=spec['id'],
                                 opening=json.dumps(start, sort_keys=True), environment_steps=len(moves),
                                 game=dict(seed=seed, moves=moves, initial=start,
                                           final=adapter.snapshot(board), result=outcome.result() if outcome else None,
                                           truncated=outcome is None, **summarize_move_decisions(decision_times))))
                if verbose:
                    print(f'[{adapter.game}] Test {index+1}/{options["games_per_baseline"]}: '
                          f'seat={1 if seat else 2}, reward={reward}, plies={len(moves)}.', flush=True)
            finally:
                opponent.close()
        return rows
    finally:
        sys.path.remove(str(BASELINES))


def baseline_matcher(adapter, options, starts, *, device, baseline_id=None, baseline_checkpoint=None,
                     baseline_rank=1, baseline_overrides=None, verbose=False):
    """Resolve and hold one opponent and its match schedule for repeated evaluation."""
    if baseline_checkpoint is not None and (baseline_id is not None or baseline_overrides):
        raise ValueError('Choose either a baseline checkpoint or a baseline from the fixed roster')
    if not starts:
        raise ValueError('Provide at least one paired opening')
    if any(adapter.outcome(adapter.restore(snapshot)) is not None for snapshot, _ in starts):
        raise ValueError('Evaluation openings must be nonterminal')

    if baseline_checkpoint is not None:
        path = resolve_actor(baseline_checkpoint, baseline_rank)
        baseline, metadata = actor_from_path(adapter.game, path, device)
        if 'board' in metadata and metadata['board'] != adapter.board_kwargs:
            raise ValueError('Baseline checkpoint uses different board options')
        baseline.eval().requires_grad_(False)
        info = dict(checkpoint=str(path), state_hash=state_hash(baseline.state_dict()))
        snapshots = [snapshot for snapshot, _ in starts]

        def play_matches(core):
            return matches(adapter, core, baseline, options['games_per_baseline'], options['max_plies'],
                           options['temperature'], options['seed'], options['baseline_temperature'], snapshots)

        return play_matches, info

    track, spec, profile = fixed_spec(adapter.game, adapter.board_kwargs, baseline_id, baseline_overrides)
    reference = Adapter(adapter.game, profile.get('board') or {})
    if adapter.snapshot(adapter.board()) != reference.snapshot(reference.board()):
        raise ValueError(f'Board differs from baseline track {track}; use a compatible baseline checkpoint')
    for snapshot, prefix in starts:
        replayed = adapter.board()
        for move in prefix:
            adapter.push(replayed, move)
        if adapter.snapshot(adapter.restore(snapshot)) != adapter.snapshot(replayed):
            raise ValueError('Fixed engine opening must replay from the configured initial board')
    info = dict(track=track, spec=spec, selection=str(BASELINE_RUN / 'selected_baselines.json'),
                source='tournament winner' if baseline_id is None else 'explicit roster choice')

    def play_matches(core):
        return fixed_matches(adapter, core, spec, profile, options, starts, verbose=verbose)

    return play_matches, info


def duel(game, agent, *, rank=1, baseline_checkpoint=None, baseline_rank=1,
         baseline_id=None, baseline_overrides=None, overrides=None, config_path=None,
         output=None):
    cfg = settings(game, overrides, config_path)
    torch.set_num_threads(cfg['threads'])
    path = resolve_actor(agent, rank)
    core, metadata = actor_from_path(game, path, cfg['device'])
    if 'board' in metadata and metadata['board'] != cfg['board']:
        raise ValueError(f'Agent was saved for board options {metadata["board"]!r}; use the same board when testing')
    adapter = Adapter(game, cfg['board'], cfg['data']['encoding_cache_size'])
    options = cfg['test']
    if options['openings'] is None:
        starts = [opening(adapter, options['opening_random_plies'], options['seed']+i)
                  for i in range(options['games_per_baseline']//2)]
    else:
        starts = [(snapshot, snapshot['native']['moves']) for snapshot in options['openings']]
    play_matches, baseline_info = baseline_matcher(
        adapter, options, starts, device=cfg['device'], baseline_id=baseline_id,
        baseline_checkpoint=baseline_checkpoint, baseline_rank=baseline_rank,
        baseline_overrides=baseline_overrides, verbose=True)
    rows = play_matches(core)
    result = dict(game=game, board=cfg['board'], agent=str(path), baseline=baseline_info,
                  test=options, **match_summary(rows, confidence=options['confidence'],
                                                bootstrap_repetitions=options['bootstrap_repetitions'],
                                                seed=options['seed']), games=rows)
    if output is None:
        output = (PROJECT / 'outputs' / 'selfplay_esp_tests' / game /
                  (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.json'))
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
    return dict(result, output=str(output))


def main(game, *, cycles=2):
    parser = argparse.ArgumentParser(description=f'{game}: HGNN self-play and modular ESP')
    subparsers = parser.add_subparsers(dest='command', required=True)
    train = subparsers.add_parser('train')
    train.add_argument('--config', type=Path)
    train.add_argument('--output', type=Path)
    train.add_argument('--cycles', type=int, default=cycles)
    train.add_argument('--collaboration-trials', type=int, default=2)
    train.add_argument('--opening-plies', type=int, default=2)
    train.add_argument('--fitness-config', type=Path, help='JSON object with Swiss fitness settings')
    test = subparsers.add_parser('test')
    test.add_argument('--config', type=Path)
    test.add_argument('--agent', type=Path, required=True)
    test.add_argument('--rank', type=int, default=1)
    test.add_argument('--output', type=Path)
    choice = test.add_mutually_exclusive_group()
    choice.add_argument('--baseline-id')
    choice.add_argument('--baseline-checkpoint', type=Path)
    test.add_argument('--baseline-rank', type=int, default=1)
    args = parser.parse_args()
    if args.command == 'train':
        result = run_game(game, config_path=args.config, output=args.output, cycles=args.cycles,
                          collaboration_trials=args.collaboration_trials, opening_plies=args.opening_plies,
                          swiss_fitness=read_json(args.fitness_config) if args.fitness_config else None)
    else:
        result = duel(game, args.agent, rank=args.rank, baseline_checkpoint=args.baseline_checkpoint,
                      baseline_rank=args.baseline_rank, baseline_id=args.baseline_id,
                      config_path=args.config, output=args.output)
    print(result['output'], flush=True)
    return result
