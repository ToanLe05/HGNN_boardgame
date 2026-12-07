"""Module-level cooperative ESP adaptation, not full GRUSM transfer learning.

One genome per HGNN, one per DNN Linear layer. Parameters evolve; architecture
and the movement-hypergraph generator stay fixed. Fitness never uses test data.
"""
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import chess
import torch
from torch import nn
from . import rules
from .config import TrainingConfig, PROJECT_ROOT, CHESS_ROOT
from hgnn_boardgame.population import ModuleESP as SharedModuleESP
from hgnn_boardgame.configuration import network_config
from .session import create_session
from .checkpoints import session_from_checkpoint, atomic_torch_save
from .supervised import cache_row, forward
from .self_play import FrozenAgentOpponent
from .rl_experiment import play, write_json
from .control import game_control, accumulate_control


def weight_groups(agent):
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


def fixed_openings(count, seed):
    rng = random.Random(seed)
    openings = []
    while len(openings) < count:
        board = chess.Board()
        moves = []
        for _ in range(8):
            if board.is_game_over(): break
            move = rng.choice(list(board.legal_moves))
            board.push(move)
            moves.append(move.uci())
        if not board.is_game_over():
            openings.append(' '.join(moves))
    return openings


def validation_puzzles(dataset_path):
    rows = json.loads(Path(dataset_path).read_text(encoding='utf-8'))
    source = Path(dataset_path).with_name('source_100.ndjson')
    expected = {}
    for line in source.read_text(encoding='utf-8').splitlines():
        puzzle = json.loads(line)['puzzle']
        expected[puzzle['PuzzleId']] = list(range(1, len(puzzle['Moves'].split()), 2))
    grouped = {}
    for row in rows:
        if row['split'] != 'validation' or row['kind'] != 'puzzle': continue
        puzzle_id, step = row['id'].rsplit('-', 1)
        grouped.setdefault(puzzle_id, []).append((int(step), cache_row(row)))
    if not grouped:
        raise ValueError('No validation puzzles')
    result = []
    for puzzle_id, samples in sorted(grouped.items()):
        samples.sort(key=lambda x:x[0])
        steps = [step for step, _ in samples]
        # Dataset deduplication can remove a step: never call that a full puzzle.
        if steps != expected.get(puzzle_id):
            continue
        result.append((puzzle_id, [sample for _, sample in samples]))
    if not result: raise ValueError('No complete reference puzzle lines')
    return result


@torch.no_grad()
def puzzle_accuracy(agent, puzzles):
    agent.eval()
    solved = correct = positions = 0
    for _, samples in puzzles:
        hits = []
        for sample in samples:
            logits, _ = forward(agent, sample)
            hits.append(logits.argmax().item() == sample['target'])
        solved += all(hits)
        correct += sum(hits)
        positions += len(hits)
    return dict(puzzle_accuracy=solved/len(puzzles), puzzles=len(puzzles), solved=solved,
                position_accuracy=correct/positions)


def fitness(alpha, accuracy, wins, games):
    if (not math.isfinite(alpha) or not math.isfinite(accuracy) or
            not 0 <= alpha <= 1 or not 0 <= accuracy <= 1 or
            games < 1 or not 0 <= wins <= games):
        raise ValueError('Invalid fitness inputs')
    return alpha*accuracy + (1-alpha)*wins/games


class PopulationEvaluator:
    def __init__(self, config, dataset_path, seed=20261106):
        self.config = config
        self.puzzles = validation_puzzles(dataset_path)
        self.openings = fixed_openings(config.fitness_self_play_games//2, seed)
        self.protocol = dict(dataset_sha256=hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
            source_sha256=hashlib.sha256(Path(dataset_path).with_name('source_100.ndjson').read_bytes()).hexdigest(),
            split='validation', puzzle_ids=[p[0] for p in self.puzzles],
            accuracy='all stored reference solver moves correct per complete puzzle line',
            openings=self.openings, games_per_agent=config.fitness_self_play_games,
            alpha=config.fitness_alpha, draw_score=0, selection='greedy legal action',
            representation=rules.REPRESENTATION_VERSION, draw_claims_enabled=False)

    def evaluate(self, agents):
        records = [dict(candidate=i, **puzzle_accuracy(a, self.puzzles), wins=0, draws=0,
                        losses=0, games=0, white_games=0, black_games=0,
                        opponents={}, control_statistics={}) for i,a in enumerate(agents)]
        pools = [FrozenAgentOpponent(agent, self.config) for agent in agents]
        games = []
        for white, black, opening_index in tournament_schedule(len(agents), self.config.fitness_self_play_games):
            game, _ = play(agents[white], pools[black], self.openings[opening_index],
                           chess.WHITE, opening_index, training=False, opponent='frozen_agent')
            games.append(dict(white=white, black=black, **game))
            for index, other, color, score in ((white,black,'white',game['score']),
                                              (black,white,'black',1-game['score'])):
                row = records[index]
                row['games'] += 1
                row[f'{color}_games'] += 1
                row['opponents'][str(other)] = row['opponents'].get(str(other), 0)+1
                row['wins' if score == 1 else 'draws' if score == .5 else 'losses'] += 1
                perspective = dict(game, color=color)
                accumulate_control(row['control_statistics'], game_control(perspective), color)
            if len(games) % 20 == 0:
                print(f'Population fitness: {len(games)}/{len(agents)*self.config.fitness_self_play_games//2} games', flush=True)
        for row in records:
            row['control_statistics']['scope'] = 'population_fitness_evaluation_current_weights'
            row['win_rate'] = row['wins']/row['games']
            row['fitness'] = fitness(self.config.fitness_alpha, row['puzzle_accuracy'], row['wins'], row['games'])
        return records, games


class ModuleESP(SharedModuleESP):
    @classmethod
    def load(cls, path):
        result = super().load(path, config_factory=TrainingConfig,
            session_factory=create_session, representation_version=rules.REPRESENTATION_VERSION)
        # Archives copied from the old monolithic C: project retain absolute
        # runtime/output paths. Rebase only that explicitly known source root.
        legacy = Path(r'/LOCAL_HOME/Downloads\HGNN_boardgame').as_posix().lower()
        defaults = TrainingConfig()
        for key in ('stockfish_path','ludii_jar','length_config_path'):
            value = str(getattr(result.config,key)).replace('\\','/').lower()
            if value == legacy or value.startswith(legacy+'/'):
                replacement = (str(Path(path).resolve().parent/'training_lengths.json')
                               if key=='length_config_path' else getattr(defaults,key))
                setattr(result.config,key,replacement)
        return result


def load_top_agent(path, rank=1):
    payload = torch.load(path, weights_only=True, map_location='cpu')
    if payload.get('schema') != 'module_esp_v1' or not 1 <= rank <= len(payload['top_agents']):
        raise ValueError('Invalid population archive or rank')
    elite = payload['top_agents'][rank-1]
    session = create_session(TrainingConfig(**network_config(elite['network_config'])))
    session.agent.load_state_dict(elite['model_state_dict'])
    session.agent.hgnn1.use_evolved_topology = elite['use_evolved_topology']
    session.control_statistics = copy.deepcopy(elite['fitness_record']['control_statistics'])
    session.agent.eval()
    return session  # Fresh optimizer: mutated weights have no valid inherited Adam moments.


def run(checkpoint, output, config_path, generations=1, resume=None):
    if generations < 1: raise ValueError('Positive generation count required')
    torch.set_num_threads(2)
    config = TrainingConfig(**json.loads(Path(config_path).read_text(encoding='utf-8')))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    archive = output/'population.pt'
    if archive.exists() and resume is None: raise FileExistsError('Use --resume or a fresh output directory')
    search = ModuleESP.load(resume) if resume else ModuleESP(session_from_checkpoint(checkpoint), config)
    if resume and asdict(search.config) != asdict(config): raise ValueError('Resume config changed')
    evaluator = PopulationEvaluator(search.config, CHESS_ROOT/'baseline_small/dataset.json')
    if resume:
        old = torch.load(resume, weights_only=True, map_location='cpu')
        if old['protocol'] != evaluator.protocol: raise ValueError('Resume evaluation protocol changed')
    for _ in range(generations):
        result = search.generation_step(evaluator, archive)
        write_json(output/'population_summary.json', dict(
            generation=result['generation'], protocol=result['protocol'],
            archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
            subpopulations={g:len(x) for g,x in result['next_subpopulations'].items()},
            top_agents=[{k:v for k,v in row.items() if k != 'model_state_dict'}
                        for row in result['top_agents']]))
        print(f'Generation {result["generation"]}: top fitness {result["top_agents"][0]["fitness_record"]["fitness"]}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', default=str(PROJECT_ROOT/'agent_config.json'))
    parser.add_argument('--generations', type=int, default=1)
    parser.add_argument('--resume')
    args = parser.parse_args()
    run(args.checkpoint, args.output, args.config, args.generations, args.resume)
