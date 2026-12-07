"""Fixed-protocol evaluation and auditable learning/transfer metrics.

Score is a match result, never puzzle accuracy or population-relative fitness.
No fitting, checkpoint selection, or transfer mapping happens in this module.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from .population import state_hash


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),
                                     allow_nan=False).encode()).hexdigest()


def write_report(path, report):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)


@torch.no_grad()
def supervised_metrics(agent, samples, forward):
    """Fixed validation only; absent value labels do not become zero labels."""
    samples=list(samples)
    if not samples:raise ValueError('Empty validation set')
    rows=[s.get('row',{}) for s in samples]
    if any(r.get('split')!='validation' for r in rows):
        raise ValueError('Supervised metrics require explicitly tagged validation samples')
    mode=agent.training;agent.eval();ce=correct=mse=mae=labels=0
    try:
        for s in samples:
            logits,value=forward(agent,s)
            ce+=F.cross_entropy(logits[None],torch.tensor([s['target']],device=logits.device)).item()
            correct+=int(logits.argmax())==s['target']
            if s.get('value') is not None:
                error=value.item()-float(s['value']);mse+=error*error;mae+=abs(error);labels+=1
    finally:agent.train(mode)
    return dict(split='validation',dataset_id=fingerprint(rows),positions=len(samples),
        cross_entropy=ce/len(samples),accuracy=correct/len(samples),value_labels=labels,
        value_mse=mse/labels if labels else None,value_mae=mae/labels if labels else None)


def match_summary(records, *, confidence=.95, bootstrap_repetitions=2000, seed=1729):
    """Candidate rewards, clustered by frozen opponent/opening with both seats.

    Truncated records have reward=None. CI estimates completed-game score;
    strict score remains null unless the entire schedule completed.
    """
    if not 0 < confidence < 1 or type(bootstrap_repetitions) is not int or bootstrap_repetitions < 0:
        raise ValueError('Invalid confidence/bootstrap budget')
    n=len(records);wins=sum(g['reward']==1 for g in records)
    draws=sum(g['reward']==0 for g in records);losses=sum(g['reward']==-1 for g in records)
    completed=wins+draws+losses;interval=None;groups={}
    for g in records:
        groups.setdefault((g['opponent'],g['opening']),[]).append(g['reward'])
    if completed and bootstrap_repetitions:
        import numpy as np
        clusters=np.array([[sum((r+1)/2 for r in rs if r is not None),sum(r is not None for r in rs)] for rs in groups.values()])
        rng=np.random.default_rng(seed)
        boot=clusters[rng.integers(len(clusters),size=(bootstrap_repetitions,len(clusters)))].sum(axis=1)
        valid=boot[:,1]>0;estimates=boot[valid,0]/boot[valid,1];tail=(1-confidence)/2
        if len(estimates):interval=np.quantile(estimates,[tail,1-tail]).tolist()
    score=(wins+.5*draws)/completed if completed else None
    return dict(wins=wins,draws=draws,losses=losses,scheduled=n,completed=completed,
        truncated=n-completed,completion_rate=completed/n if n else None,
        truncation_rate=(n-completed)/n if n else None,score=score if n and completed==n else None,
        completed_score=score,score_interval=interval,confidence=confidence,
        interval_method='opponent-opening-seat-pair bootstrap',interval_score='completed_score',
        bootstrap_clusters=len(groups),bootstrap_repetitions=bootstrap_repetitions,
        p1_games=sum(bool(g['seat']) for g in records),p2_games=sum(not g['seat'] for g in records),
        mean_plies=sum(g['environment_steps'] for g in records)/n if n else None)


class FixedOpponentEvaluator:
    """Freeze opponents once; replay identical openings in both seats.

    Adapter supplies board_factory, snapshot, restore, action_names, forward and
    push. All policies get one greedy neural forward per decision, no search.
    An unfinished evaluation has score=None, never an invented draw.
    """
    def __init__(self, adapter, opponents, openings=None, max_plies=1000):
        if not opponents or type(max_plies)is not int or max_plies<1:
            raise ValueError('Nonempty fixed opponents and positive ply budget required')
        self.adapter=adapter;self.max_plies=max_plies
        self.opponents={str(k):copy.deepcopy(getattr(v,'agent',v)).eval().requires_grad_(False)
                        for k,v in opponents.items()}
        self.openings=copy.deepcopy(openings if openings is not None else [adapter.snapshot(adapter.board_factory())])
        if not self.openings:raise ValueError('Nonempty opening schedule required')
        for opening in self.openings:
            if adapter.restore(opening).outcome() is not None:raise ValueError('Opening already terminal')
        self.protocol=dict(game=adapter.game,openings=self.openings,
            opponents={k:dict(state_hash=state_hash(v.state_dict()),network_config=v.network_config)
                       for k,v in self.opponents.items()},
            inference=dict(neural_forwards_per_decision=1,selection='greedy',search_nodes=0,
                           max_plies=max_plies),seats=[True,False],
            truncation='incomplete score is null',environment_step_unit='one applied game action')
        self.protocol_id=fingerprint(self.protocol)

    @torch.no_grad()
    def evaluate(self, agent, *, confidence=.95, bootstrap_repetitions=2000, seed=1729):
        if fingerprint(self.protocol)!=self.protocol_id:
            raise ValueError('Frozen evaluation protocol was modified')
        for name,opponent in self.opponents.items():
            saved=self.protocol['opponents'][name]
            if state_hash(opponent.state_dict())!=saved['state_hash'] or opponent.network_config!=saved['network_config']:
                raise ValueError('Frozen opponent was modified')
        mode=agent.training;agent.eval();games=[];start=time.perf_counter()
        try:
            for opponent_id,opponent in self.opponents.items():
                for opening_index,opening in enumerate(self.openings):
                    for seat in (True,False):
                        board=self.adapter.restore(copy.deepcopy(opening));moves=[];decision_seconds=[]
                        for _ in range(self.max_plies):
                            if board.outcome() is not None:break
                            obs=self.adapter.snapshot(board)
                            policy=agent if bool(board.turn)==seat else opponent
                            began=time.perf_counter();logits,_=self.adapter.forward(policy,obs)
                            names=self.adapter.action_names(obs)
                            if not names or len(logits)!=len(names):raise ValueError('Invalid legal policy output')
                            action=names[int(logits.argmax())]
                            decision_seconds.append(time.perf_counter()-began)
                            self.adapter.push(board,action);moves.append(action)
                        outcome=board.outcome()
                        reward=None if outcome is None else (0 if outcome.winner is None else
                                                             1 if bool(outcome.winner)==seat else -1)
                        games.append(dict(opponent=opponent_id,opening=opening_index,seat=seat,
                            finished=outcome is not None,reward=reward,moves=moves,
                            environment_steps=len(moves),inference_seconds=sum(decision_seconds)))
        finally:agent.train(mode)
        summary=match_summary(games,confidence=confidence,bootstrap_repetitions=bootstrap_repetitions,seed=seed)
        per_opponent={name:match_summary([g for g in games if g['opponent']==name],
            confidence=confidence,bootstrap_repetitions=bootstrap_repetitions,seed=seed) for name in self.opponents}
        return dict(schema='board_metrics_v1',protocol_id=self.protocol_id,protocol=self.protocol,
            candidate_state_hash=state_hash(agent.state_dict()),
            candidate_network_config=copy.deepcopy(agent.network_config),
            games=len(games),completed_games=summary['completed'],truncated_games=summary['truncated'],
            **summary,per_opponent=per_opponent,evaluation_seconds=time.perf_counter()-start,
            evaluation_environment_steps=sum(g['environment_steps'] for g in games),
            inference_seconds=sum(g['inference_seconds'] for g in games),records=games)


class LearningCurve:
    """Record evaluation at predeclared environment-step milestones.

    target_updates counts ALL target optimization steps (including supervised),
    not just SAC actor steps. Source pretraining must be excluded explicitly.
    """
    def __init__(self, game, arm, schedule, provenance):
        schedule=list(schedule)
        if not schedule or schedule[0]!=0 or any(type(x)is not int or x<0 for x in schedule) or any(
                b<=a for a,b in zip(schedule,schedule[1:])):raise ValueError('Schedule must increase from zero')
        if arm not in ('transfer','scratch','baseline'):raise ValueError('Unknown learning arm')
        if not provenance:raise ValueError('Checkpoint/data provenance required')
        if arm=='transfer' and any(not provenance.get(k) for k in ('source_game','source_checkpoint','mapping')):
            raise ValueError('Transfer provenance requires source_game, source_checkpoint and mapping')
        self.game=game;self.arm=arm;self.schedule=schedule;self.provenance=copy.deepcopy(provenance);self.points=[]

    def record(self, evaluation, *, environment_steps, training_seconds, actor_updates,
               critic_updates, target_updates):
        counters=(environment_steps,actor_updates,critic_updates,target_updates)
        if any(type(x)is not int or x<0 for x in counters) or not math.isfinite(training_seconds) or training_seconds<0:
            raise ValueError('Known nonnegative counters/time required')
        if target_updates<actor_updates+critic_updates:
            raise ValueError('Target update count must include both actor and critic steps')
        if len(self.points)>=len(self.schedule) or environment_steps!=self.schedule[len(self.points)]:
            raise ValueError('Evaluation does not match the declared schedule')
        if evaluation.get('score') is None or not math.isfinite(evaluation['score']) or not 0<=evaluation['score']<=1:
            raise ValueError('Incomplete or invalid score cannot enter a learning curve')
        if fingerprint(evaluation['protocol'])!=evaluation['protocol_id']:
            raise ValueError('Evaluation protocol fingerprint mismatch')
        if evaluation['protocol']['game']!=self.game:raise ValueError('Wrong game')
        if not self.points and (any(counters) or training_seconds!=0):
            raise ValueError('Zero-shot point must have zero target steps, updates and training time')
        if self.points:
            prev=self.points[-1]
            if evaluation['protocol_id']!=prev['evaluation']['protocol_id']:raise ValueError('Evaluation protocol changed')
            if any(x<prev[k] for x,k in zip(counters,('environment_steps','actor_updates','critic_updates','target_updates'))) or training_seconds<prev['training_seconds']:
                raise ValueError('Counters must be cumulative')
        self.points.append(dict(environment_steps=environment_steps,training_seconds=training_seconds,
            actor_updates=actor_updates,critic_updates=critic_updates,target_updates=target_updates,
            evaluation=copy.deepcopy(evaluation)))

    def report(self):
        return dict(schema='learning_curve_v1',game=self.game,arm=self.arm,schedule=self.schedule,
                    provenance=self.provenance,points=self.points)


def _curve(value):
    raw=value.report() if isinstance(value,LearningCurve) else value
    checked=LearningCurve(raw['game'],raw['arm'],raw['schedule'],raw['provenance'])
    for point in raw['points']:
        checked.record(point['evaluation'],**{k:point[k] for k in (
            'environment_steps','training_seconds','actor_updates','critic_updates','target_updates')})
    return checked.report()


def curve_metrics(curve, threshold=.5, axis='environment_steps'):
    c=_curve(curve);points=c['points']
    if axis not in ('environment_steps','training_seconds') or not 0<=threshold<=1 or not points:
        raise ValueError('Invalid curve, axis or score threshold')
    xs=[p[axis] for p in points];ys=[p['evaluation']['score'] for p in points]
    if any(y is None or not 0<=y<=1 for y in ys) or any(b<a for a,b in zip(xs,xs[1:])):
        raise ValueError('Invalid curve coordinates')
    area=sum((b-a)*(u+v)/2 for a,b,u,v in zip(xs,xs[1:],ys,ys[1:]))
    reached=next((x for x,y in zip(xs,ys) if y>=threshold),None)
    return dict(axis=axis,auc=area,normalized_auc=area/(xs[-1]-xs[0]) if xs[-1]>xs[0] else None,
                start=xs[0],end=xs[-1],threshold=threshold,first_observed_threshold=reached,
                schedule_complete=len(points)==len(c['schedule']),interpolation='trapezoid; threshold observed only')


def compare_transfer(transfer, scratch, threshold=.5):
    a,b=_curve(transfer),_curve(scratch)
    if a['arm']!='transfer' or b['arm']!='scratch' or a['game']!=b['game'] or a['schedule']!=b['schedule']:
        raise ValueError('Require transfer/scratch arms with identical game and schedule')
    if len(a['points'])!=len(a['schedule']) or len(b['points'])!=len(b['schedule']):
        raise ValueError('Both scheduled curves must be complete')
    deltas=[]
    for left,right in zip(a['points'],b['points']):
        if left['evaluation']['protocol_id']!=right['evaluation']['protocol_id'] or any(
                left[k]!=right[k] for k in ('environment_steps','actor_updates','critic_updates','target_updates')):
            raise ValueError('Opponent/inference protocol or training budgets differ')
        deltas.append(dict(environment_steps=left['environment_steps'],
                           score_delta=left['evaluation']['score']-right['evaluation']['score']))
    x,y=curve_metrics(a,threshold),curve_metrics(b,threshold)
    return dict(game=a['game'],zero_shot_score=a['points'][0]['evaluation']['score'],
        zero_shot_control_score=b['points'][0]['evaluation']['score'],zero_shot_delta=deltas[0]['score_delta'],
        fine_tune_score_delta=deltas[-1]['score_delta'] if len(deltas)>1 else None,score_deltas=deltas,
        transfer=x,scratch=y,auc_delta=x['auc']-y['auc'],
        normalized_auc_delta=None if x['normalized_auc'] is None else x['normalized_auc']-y['normalized_auc'],
        transfer_time_curve=curve_metrics(a,threshold,'training_seconds'),
        scratch_time_curve=curve_metrics(b,threshold,'training_seconds'),
        provenance=dict(transfer=a['provenance'],scratch=b['provenance']))


def forgetting_metrics(before, after):
    if any(fingerprint(r['protocol'])!=r['protocol_id'] for r in (before,after)):
        raise ValueError('Source evaluation protocol fingerprint mismatch')
    if before['protocol_id']!=after['protocol_id'] or before['score'] is None or after['score'] is None:
        raise ValueError('Forgetting requires complete source evaluations under the same protocol')
    return dict(source_game=before['protocol']['game'],score_before=before['score'],
        score_after=after['score'],forgetting=before['score']-after['score'],
        retained_delta=after['score']-before['score'],protocol_id=before['protocol_id'],
        checkpoint_before=before['candidate_state_hash'],checkpoint_after=after['candidate_state_hash'])


def main():
    import argparse
    parser=argparse.ArgumentParser(description='Compare recorded metrics without fitting or evaluating new models')
    sub=parser.add_subparsers(dest='operation',required=True)
    compare=sub.add_parser('compare-transfer')
    compare.add_argument('--transfer',type=Path,required=True)
    compare.add_argument('--scratch',type=Path,required=True)
    compare.add_argument('--threshold',type=float,default=.5)
    forget=sub.add_parser('forgetting')
    forget.add_argument('--before',type=Path,required=True);forget.add_argument('--after',type=Path,required=True)
    for cmd in (compare,forget):cmd.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    read=lambda path:json.loads(path.read_text(encoding='utf-8'))
    report=(compare_transfer(read(args.transfer),read(args.scratch),args.threshold)
            if args.operation=='compare-transfer' else forgetting_metrics(read(args.before),read(args.after)))
    write_report(args.output,report)


if __name__=='__main__':main()
