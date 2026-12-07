"""Bizingo evaluation adapter for shared modular ESP (validation only)."""
from hgnn_boardgame.diagnostics import policy_diagnostics
import argparse
import hashlib
import json
from pathlib import Path
import torch
from hgnn_boardgame.population import ModuleESP as BaseESP, tournament_schedule, fitness
from .config import TrainingConfig, BIZINGO_ROOT
from .session import create_session
from .checkpoints import session_from_checkpoint,metadata,validate
from .rules import Board,REPRESENTATION_VERSION
from .supervised import read_rows, validate_splits, cache_row, forward
from .self_play import play_game


class ModuleESP(BaseESP):
    @classmethod
    def load(cls,path):
        payload=torch.load(path,weights_only=True,map_location='cpu')
        validate({'metadata':payload['protocol'].get('checkpoint_metadata')})
        return super().load(path,config_factory=TrainingConfig,session_factory=create_session,
                            representation_version=REPRESENTATION_VERSION)


def fixed_openings(count,seed=1729):
    import random
    rng=random.Random(seed); openings=[]
    for _ in range(count):
        board=Board()
        for _ in range(4):
            if board.outcome() is not None: break
            board.push(rng.choice(list(board.legal_moves)))
        openings.append(list(board.moves))
    return openings


class PopulationEvaluator:
    def __init__(self, config, dataset_path, max_plies=400):
        self.config = config
        rows = read_rows(dataset_path)
        validate_splits(rows)
        self.samples = [cache_row(row) for row in rows if row['split']=='validation']
        if not self.samples: raise ValueError('Validation samples required')
        self.max_plies = max_plies
        self.openings=fixed_openings(config.fitness_self_play_games//2)
        self.protocol = dict(checkpoint_metadata=metadata(),representation=REPRESENTATION_VERSION, split='validation',
            dataset_sha256=hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
            accuracy='all reference moves correct per validation game_id', draw_score=0,
            alpha=config.fitness_alpha, max_plies=max_plies, truncation='reject generation',
            colors='white_games=player1, black_games=player2',openings=self.openings,opening_seed=1729)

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
        for p1,p2,opening in tournament_schedule(len(agents), self.config.fitness_self_play_games):
            game = play_game(agents[p1],agents[p2],board=Board(moves=self.openings[opening]),temperature=0,max_plies=self.max_plies)
            if not game['finished']:
                raise RuntimeError('Truncated fitness game: increase max_plies; generation not committed')
            games.append(dict(player1=p1,player2=p2,opening=self.openings[opening],result=game['result'],moves=game['moves']))
            for index, opponent, color in ((p1,p2,True),(p2,p1,False)):
                row = records[index]
                row['games'] += 1
                row['white_games' if color else 'black_games'] += 1
                row['opponents'][str(opponent)] = row['opponents'].get(str(opponent),0)+1
                row['draws' if game['winner'] is None else 'wins' if game['winner']==color else 'losses'] += 1
        for row in records:
            row['fitness'] = fitness(self.config.fitness_alpha,row['puzzle_accuracy'],row['wins'],row['games'])
        return records,games


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint')
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=(Path(__file__).resolve().parents[1] / 'outputs' / 'bizingo' / 'population'))
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--generations',type=int,default=1)
    parser.add_argument('--max-plies',type=int,default=400)
    args = parser.parse_args()
    if args.generations < 1: parser.error('generations must be positive')
    if bool(args.resume)==bool(args.checkpoint): parser.error('choose checkpoint or resume')
    esp = ModuleESP.load(args.resume) if args.resume else ModuleESP(session_from_checkpoint(args.checkpoint))
    evaluator = PopulationEvaluator(esp.config,args.dataset,args.max_plies)
    args.output.mkdir(parents=True,exist_ok=True)
    for _ in range(args.generations):
        payload = esp.generation_step(evaluator,args.output/'population.pt')
        (args.output/'behavior_diagnostics.json').write_text(json.dumps(dict(
            stages=payload['behavior_diagnostics'], parent_preserved=payload['parent_preserved']),indent=2),encoding='utf-8')
        (args.output/'metrics.json').write_text(json.dumps(payload['records'],indent=2),encoding='utf-8')


if __name__ == '__main__': main()
