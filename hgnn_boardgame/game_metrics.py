"""Connect the shared metric protocol to an existing game adapter, without fitting."""
import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from .metrics import FixedOpponentEvaluator, LearningCurve, supervised_metrics, write_report


def create_evaluator(game, opponents, *, openings=None, board_kwargs=None, max_plies=1000):
    replay=importlib.import_module(game+'.replay_rl')
    if game=='Chess':
        chess=importlib.import_module('chess');factory=lambda:chess.Board(**(board_kwargs or {}))
        push=lambda board,move:board.push_uci(move)
    else:
        rules=importlib.import_module(game+'.rules');factory=lambda:rules.Board(**(board_kwargs or {}))
        push=lambda board,move:board.push(move)
    adapter=SimpleNamespace(game=game,board_factory=factory,snapshot=replay.snapshot,
        restore=replay.restore if hasattr(replay,'restore') else None,forward=replay.forward,
        action_names=(lambda obs: replay.encode(obs)[3]) if game=='Chess' else
                     (lambda obs: replay.encode(obs)['moves']),push=push)
    return FixedOpponentEvaluator(adapter,opponents,openings,max_plies)


def validation_metrics(game, agent, samples):
    forward=importlib.import_module(game+'.supervised').forward
    return supervised_metrics(agent,samples,forward)


def train_with_metrics(evaluator, learner, schedule, collect, *, arm, provenance, updates=64):
    """Collect whole episodes, evaluate at EXACT scheduled action counts.

    `collect(remaining_steps)` must return a finished/truncated game dict with
    rows and environment_steps. A crossing episode is refused rather than
    comparing unequal budgets. This runner starts with fresh target counters.
    """
    if learner.updates or learner.actor_updates or learner.environment_steps!=0 or learner.training_seconds!=0:
        raise ValueError('Use a fresh target learner for a zero-update comparison')
    curve=LearningCurve(evaluator.adapter.game,arm,schedule,provenance)
    curve.record(evaluator.evaluate(learner.actor),environment_steps=0,training_seconds=0,
                 actor_updates=0,critic_updates=0,target_updates=0)
    for milestone in curve.schedule[1:]:
        while learner.environment_steps<milestone:
            remaining=milestone-learner.environment_steps
            game=collect(remaining)
            if 'elapsed_seconds' not in game and 'seconds' not in game:
                raise ValueError('Collector must report measured elapsed time')
            steps=game.get('environment_steps',len(game.get('moves',[])))
            if not 0<steps<=remaining:raise ValueError('Collector exceeded schedule or made no progress')
            learner.record_collection(game)
            if game.get('finished') and game.get('rows'):
                learner.buffer.add_episode(game['rows']);learner.train_updates(updates)
        curve.record(evaluator.evaluate(learner.actor),environment_steps=learner.environment_steps,
            training_seconds=learner.training_seconds,actor_updates=learner.actor_updates,
            critic_updates=learner.updates,target_updates=learner.actor_updates+learner.updates)
    return curve


def main(game):
    parser=argparse.ArgumentParser(description='Fixed-opponent, both-seat evaluation; no target learning')
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--opponent',type=Path,action='append',required=True)
    parser.add_argument('--openings',type=Path,help='JSON list of game observation snapshots')
    parser.add_argument('--board-kwargs',default='{}',help='JSON Board constructor arguments')
    parser.add_argument('--max-plies',type=int,default=1000)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--confidence',type=float,default=.95)
    parser.add_argument('--bootstrap-repetitions',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=1729)
    args=parser.parse_args()
    loader=importlib.import_module(game+'.checkpoints').session_from_checkpoint
    candidate=loader(args.checkpoint)
    opponents={str(p.resolve()):loader(p).agent for p in args.opponent}
    evaluator=create_evaluator(game,opponents,openings=json.loads(args.openings.read_text(encoding='utf-8')) if args.openings else None,
        board_kwargs=json.loads(args.board_kwargs),max_plies=args.max_plies)
    report=evaluator.evaluate(candidate.agent,confidence=args.confidence,
        bootstrap_repetitions=args.bootstrap_repetitions,seed=args.seed)
    report['candidate_checkpoint']=str(args.checkpoint.resolve())
    write_report(args.output,report)
    print(json.dumps({k:report[k] for k in ('score','wins','draws','losses','truncated_games')},indent=2))
