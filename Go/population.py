"""Go evaluation adapter for shared modular ESP (validation only)."""
from hgnn_boardgame.diagnostics import policy_diagnostics
import argparse
import hashlib
import json
from pathlib import Path
import torch
from hgnn_boardgame.population import ModuleESP as BaseESP, tournament_schedule, fitness
from .config import TrainingConfig, GO_ROOT
from .session import create_session
from .checkpoints import session_from_checkpoint
from .rules import Board, REPRESENTATION_VERSION
from .supervised import read_rows, validate_splits, cache_row, forward
from .self_play import play_game


class ModuleESP(BaseESP):
    @classmethod
    def load(cls,path):
        from dataclasses import replace
        payload=torch.load(path,weights_only=True,map_location='cpu')
        saved=payload['config']
        factory=lambda config:create_session(replace(config,board_size=saved['board_size'],komi=saved['komi']))
        return super().load(path,config_factory=TrainingConfig,session_factory=factory,
                            representation_version=REPRESENTATION_VERSION)


def fixed_openings(count,size,komi,seed=1729):
    import random
    from .rules import PASS
    rng=random.Random(seed); openings=[]
    for _ in range(count):
        board=Board(size,komi)
        for _ in range(min(4,size*size//2)):
            moves=[m for m in board.legal_moves if m!=PASS]
            if not moves: break
            board.push(rng.choice(moves))
        openings.append(list(board.moves))
    return openings


class PopulationEvaluator:
    def __init__(self, config, dataset_path, max_plies=1000):
        self.config = config
        rows = read_rows(dataset_path)
        validate_splits(rows)
        self.samples = [cache_row(row) for row in rows if row['split']=='validation']
        if not self.samples: raise ValueError('Validation samples required')
        from .rules import restore
        if any((restore(r['observation']).size,restore(r['observation']).komi)!=(config.board_size,config.komi) for r in rows):
            raise ValueError('Dataset/evaluator size or komi mismatch')
        self.max_plies = max_plies
        self.openings=fixed_openings(config.fitness_self_play_games//2,config.board_size,config.komi)
        self.protocol = dict(representation=REPRESENTATION_VERSION, split='validation',
            dataset_sha256=hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
            accuracy='all reference moves correct per validation game_id', draw_score=0,
            alpha=config.fitness_alpha, max_plies=max_plies, truncation='reject generation',
            colors='black_games=black, white_games=white',board_size=config.board_size,komi=config.komi,
            openings=self.openings,opening_seed=1729)

    def diagnose(self, agents, references=None):
        return policy_diagnostics(agents, self.samples, forward, references)

    @torch.no_grad()
    def evaluate(self, agents):
        records = []
        for i,agent in enumerate(agents):
            groups = {}
            for sample in self.samples:
                hit = int(forward(agent,sample)[0].argmax()) == sample['target']
                groups.setdefault(str(sample['row']['game_id']),[]).append(hit)
            accuracy = sum(all(hits) for hits in groups.values())/len(groups)
            records.append(dict(candidate=i,puzzle_accuracy=accuracy,wins=0,draws=0,losses=0,
                games=0,white_games=0,black_games=0,opponents={}))
        games = []
        for black,white,opening in tournament_schedule(len(agents), self.config.fitness_self_play_games):
            game = play_game(agents[black],agents[white],board=Board(self.config.board_size,self.config.komi,moves=self.openings[opening]),temperature=0,max_plies=self.max_plies)
            if not game['finished']:
                raise RuntimeError('Truncated fitness game: increase max_plies; generation not committed')
            games.append(dict(black=black,white=white,opening=self.openings[opening],result=game['result'],moves=game['moves'],score=game['score']))
            for index, opponent, color in ((black,white,True),(white,black,False)):
                row = records[index]
                row['games'] += 1
                row['black_games' if color else 'white_games'] += 1
                row['opponents'][str(opponent)] = row['opponents'].get(str(opponent),0)+1
                row['draws' if game['winner'] is None else 'wins' if game['winner']==color else 'losses'] += 1
        for row in records:
            row['fitness'] = fitness(self.config.fitness_alpha,row['puzzle_accuracy'],row['wins'],row['games'])
        return records,games


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint')
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=GO_ROOT/'population_run')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--generations',type=int,default=1)
    parser.add_argument('--max-plies',type=int,default=1000)
    args = parser.parse_args()
    if args.generations < 1: parser.error('generations must be positive')
    if bool(args.resume)==bool(args.checkpoint): parser.error('choose --checkpoint or --resume')
    esp = ModuleESP.load(args.resume) if args.resume else ModuleESP(session_from_checkpoint(args.checkpoint))
    evaluator = PopulationEvaluator(esp.config,args.dataset,args.max_plies)
    args.output.mkdir(parents=True,exist_ok=True)
    for _ in range(args.generations):
        payload = esp.generation_step(evaluator,args.output/'population.pt')
        (args.output/'behavior_diagnostics.json').write_text(json.dumps(dict(
            stages=payload['behavior_diagnostics'], parent_preserved=payload['parent_preserved']),indent=2),encoding='utf-8')
        (args.output/'metrics.json').write_text(json.dumps(payload['records'],indent=2),encoding='utf-8')


if __name__ == '__main__': main()
