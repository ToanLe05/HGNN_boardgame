"""Orchestrate supervised warm start and complete-game replay SAC."""
import argparse
import json
from pathlib import Path
from .config import GO_ROOT, TrainingConfig
from .rules import Board, restore
from .supervised import train, read_rows, cache_row, evaluate
from .self_play import play_game
from .replay_rl import DiscreteSAC
from .checkpoints import save_checkpoint


def run(dataset, output, epochs=50, games=10, max_plies=1000, metric_evaluator=None):
    if games < 1 or max_plies < 1: raise ValueError('Invalid rollout budget')
    output = Path(output)
    sample = restore(read_rows(dataset)[0]['observation'])
    session, supervised = train(dataset,output/'supervised',epochs=epochs,evaluate_test=False,config=TrainingConfig(board_size=sample.size,komi=sample.komi))
    learner = DiscreteSAC(session)
    reports = []
    fixed_evaluations = []
    if metric_evaluator is not None:
        fixed_evaluations.append(dict(training=learner.training_state(), evaluation=metric_evaluator.evaluate(learner.actor)))
    for _ in range(games):
        result = play_game(session.agent,session.agent,board=Board(session.config.board_size,session.config.komi),max_plies=max_plies)
        learner.record_collection(result)
        if result['finished'] and result['rows']:
            learner.buffer.add_episode(result['rows'])
            result['training'] = learner.train_updates(max(1,len(result['rows'])//16))
            session.completed_games += 1
        reports.append({k:v for k,v in result.items() if k != 'rows'})
        if metric_evaluator is not None:
            fixed_evaluations.append(dict(training=learner.training_state(), evaluation=metric_evaluator.evaluate(learner.actor)))
    save_checkpoint(session,output/'actor.pt')
    learner.save(output/'sac.pt')
    learner.buffer.save(output/'replay.gz')
    final_test = evaluate(session.agent,[cache_row(r) for r in read_rows(dataset) if r['split']=='test'])
    report = dict(supervised=supervised, final_test=final_test, self_play=reports, sac_updates=learner.updates, sac_training=learner.training_state(),
                  completed_training_games=session.completed_games, fixed_evaluations=fixed_evaluations)
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=GO_ROOT/'report_run')
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--games',type=int,default=10)
    parser.add_argument('--max-plies',type=int,default=1000)
    args=parser.parse_args()
    run(args.dataset,args.output,args.epochs,args.games,args.max_plies)


if __name__ == '__main__': main()
