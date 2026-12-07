"""Runnable puzzle -> elite self-play -> modular memetic ESP report pipeline.

Test is read only by final_test(), after the final validation-based selection.
The population settings are taken unchanged from agent_config.json.
"""
import copy
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import chess
import torch
import torch.nn.functional as F

from . import rules
from .config import TrainingConfig, PROJECT_ROOT, CHESS_ROOT
from .session import create_session
from .checkpoints import save_checkpoint, session_from_checkpoint
from .population import (ModuleESP, PopulationEvaluator, tournament_schedule,
                         puzzle_accuracy, fitness, load_top_agent, state_hash)
from .supervised import cache_row, puzzle_rows, evaluate, forward
from .self_play import FrozenAgentOpponent, train_round
from .replay_rl import DiscreteSAC
from .rl_experiment import play
from .control import game_control, accumulate_control


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)


def load_splits(dataset):
    rows = puzzle_rows(json.loads(Path(dataset).read_text(encoding='utf-8')))
    groups = {split:{r['group'] for r in rows if r['split']==split}
              for split in ('train','validation','test')}
    if any(groups[a] & groups[b] for a,b in
           [('train','validation'),('train','test'),('validation','test')]):
        raise ValueError('Source-game leakage across splits')
    if any(not x for x in groups.values()):
        raise ValueError('Empty split')
    # Do not encode or evaluate test positions during population search.
    cached = {s:[cache_row(r) for r in rows if r['split']==s]
              for s in ('train','validation')}
    return rows, groups, cached


def train_puzzles(agent, train, validation, config, epochs, seed):
    agent.requires_grad_(True)
    optimizer = torch.optim.Adam(agent.parameters(),lr=config.learning_rate)
    before = evaluate(agent,validation)
    best_loss, best_state, best_epoch = before['cross_entropy'],copy.deepcopy(agent.state_dict()),0
    rng = random.Random(seed)
    curve = []
    training_started=time.perf_counter();supervised_updates=0;training_examples=0
    for epoch in range(1,epochs+1):
        agent.train()
        order = list(train)
        rng.shuffle(order)
        for start in range(0,len(order),16):
            optimizer.zero_grad()
            losses = []
            for sample in order[start:start+16]:
                logits,value = forward(agent,sample)
                losses.append(F.cross_entropy(logits[None],torch.tensor([sample['target']]))+
                              .5*F.mse_loss(value.squeeze(),torch.tensor(sample['value'])))
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite supervised loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(),2.)
            optimizer.step()
            supervised_updates+=1;training_examples+=len(order[start:start+16])
        score = evaluate(agent,validation)
        curve.append(dict(epoch=epoch,validation=score,training_seconds=time.perf_counter()-training_started,
                          supervised_updates=supervised_updates,training_examples=training_examples,environment_steps=0))
        if score['cross_entropy'] < best_loss:
            best_loss,best_state,best_epoch = score['cross_entropy'],copy.deepcopy(agent.state_dict()),epoch
    agent.load_state_dict(best_state)
    agent.eval()
    from .metrics import validation_metrics
    return dict(before=before,after=evaluate(agent,validation),
                validation_standard=validation_metrics(agent,validation),best_epoch=best_epoch,curve=curve)


_WORKER_AGENTS = None
_WORKER_CONFIG = None


def _init_worker(states, network, configuration, evolved_topologies=None):
    global _WORKER_AGENTS, _WORKER_CONFIG
    torch.set_num_threads(1)
    _WORKER_CONFIG = TrainingConfig(**configuration)
    _WORKER_AGENTS = []
    if evolved_topologies is None:
        evolved_topologies = [False] * len(states)  # Legacy worker bundles.
    if len(evolved_topologies) != len(states):
        raise ValueError('Missing worker topology flags')
    for state, enabled in zip(states, evolved_topologies):
        agent = create_session(TrainingConfig(**network)).agent
        agent.load_state_dict(state)
        agent.hgnn1.use_evolved_topology = enabled
        agent.eval().requires_grad_(False)
        _WORKER_AGENTS.append(agent)


def _fitness_game(task):
    white,black,index,opening = task
    pool = FrozenAgentOpponent(_WORKER_AGENTS[black],_WORKER_CONFIG)
    game,_ = play(_WORKER_AGENTS[white],pool,opening,chess.WHITE,index,
                  training=False,opponent='frozen_agent')
    # Compute control in the worker as it replays every position of the game.
    white_control = game_control(game)
    black_control = game_control(dict(game,color='black'))
    return white,black,game,white_control,black_control


def fitness_worker(input_path,output_path,index,count):
    """File-based IPC also works where Windows named pipes are restricted."""
    bundle = torch.load(input_path,weights_only=True,map_location='cpu')
    _init_worker(bundle['states'],bundle['network'],bundle['configuration'],bundle.get('evolved_topologies'))
    results = []
    for position in range(index,len(bundle['tasks']),count):
        result = _fitness_game(bundle['tasks'][position])
        results.append(dict(position=position,result=result))
        if len(results)%10==0:
            write_json(str(output_path)+'.progress.json',dict(completed=len(results)))
    write_json(output_path,results)


class ParallelEvaluator(PopulationEvaluator):
    """Same schedule/rules/fitness as PopulationEvaluator; independent game workers."""
    def __init__(self,config,dataset_path,workers=1,seed=20261106):
        super().__init__(config,dataset_path,seed)
        self.workers = workers

    def evaluate(self,agents):
        if self.workers == 1:
            return super().evaluate(agents)
        records = [dict(candidate=i,**puzzle_accuracy(a,self.puzzles),wins=0,draws=0,
                        losses=0,games=0,white_games=0,black_games=0,opponents={},
                        control_statistics={}) for i,a in enumerate(agents)]
        tasks = [(w,b,i,self.openings[i]) for w,b,i in
                 tournament_schedule(len(agents),self.config.fitness_self_play_games)]
        states = [a.state_dict() for a in agents]
        games = []
        started = time.monotonic()
        workspace = Path(self.config.length_config_path).parent/'fitness_workers'
        workspace.mkdir(parents=True,exist_ok=True)
        input_path = workspace/'input.pt'
        torch.save(dict(states=states,network=agents[0].network_config,
                        configuration=asdict(self.config),tasks=tasks,
                        evolved_topologies=[a.hgnn1.use_evolved_topology for a in agents]),input_path)
        processes,logs,outputs = [],[],[]
        try:
            for i in range(self.workers):
                destination = workspace/f'worker_{i}.json'
                destination.unlink(missing_ok=True)
                Path(str(destination)+'.progress.json').unlink(missing_ok=True)
                outputs.append(destination)
                log = (workspace/f'worker_{i}.log').open('w',encoding='utf-8')
                logs.append(log)
                processes.append(subprocess.Popen([sys.executable,'-m','Chess.report_pipeline',
                    '--fitness-worker',str(input_path),str(destination),str(i),str(self.workers)],
                    cwd=PROJECT_ROOT,stdout=log,stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)))
            last_progress = -1
            while any(p.poll() is None for p in processes):
                done = 0
                for p,d in zip(processes,outputs):
                    if p.poll() not in (None,0):
                        raise RuntimeError('Fitness worker failed; inspect fitness_workers/*.log')
                    progress = Path(str(d)+'.progress.json')
                    if d.exists():
                        done += len(json.loads(d.read_text(encoding='utf-8')))
                    elif progress.exists():
                        done += json.loads(progress.read_text(encoding='utf-8'))['completed']
                if done!=last_progress:
                    print(f'FITNESS {done}/{len(tasks)} games; elapsed={time.monotonic()-started:.1f}s',flush=True)
                    last_progress = done
                time.sleep(.5)
            if any(p.returncode for p in processes):
                raise RuntimeError('Fitness worker failed; inspect fitness_workers/*.log')
            combined = [row for d in outputs for row in json.loads(d.read_text(encoding='utf-8'))]
            if sorted(row['position'] for row in combined)!=list(range(len(tasks))):
                raise ValueError('Incomplete/duplicate worker game results')
            # Preserve original schedule order regardless of worker timing.
            for item in sorted(combined,key=lambda row:row['position']):
                w,b,game,wcontrol,bcontrol = item['result']
                games.append(dict(white=w,black=b,**game))
                for index,other,color,score,control in [
                    (w,b,'white',game['score'],wcontrol),
                    (b,w,'black',1-game['score'],bcontrol)]:
                    row = records[index]
                    row['games'] += 1
                    row[color+'_games'] += 1
                    row['opponents'][str(other)] = row['opponents'].get(str(other),0)+1
                    row['wins' if score==1 else 'draws' if score==.5 else 'losses'] += 1
                    accumulate_control(row['control_statistics'],control,color)
            print(f'FITNESS {len(games)}/{len(tasks)} games; elapsed={time.monotonic()-started:.1f}s',flush=True)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
            for log in logs: log.close()
            # Temporary worker inputs contain the whole population, including
            # low-ranked actors. They are removed after the stage, never elites.
            input_path.unlink(missing_ok=True)
            for destination in outputs:
                destination.unlink(missing_ok=True)
                Path(str(destination)+'.progress.json').unlink(missing_ok=True)
        for row in records:
            row['control_statistics']['scope'] = 'population_fitness_evaluation_current_weights'
            row['win_rate'] = row['wins']/row['games']
            row['fitness'] = fitness(self.config.fitness_alpha,row['puzzle_accuracy'],row['wins'],row['games'])
        return records,games


class ReportExperiment:
    """One object reused across the notebook's train/evolve cycles."""
    def __init__(self,config_path,output,*,cycles=3,puzzle_epochs=5,
                 self_play_games=2,sac_updates=64,workers=4,seed=20261106,metric_evaluator=None):
        self.metric_evaluator=metric_evaluator
        if cycles<1 or puzzle_epochs<1 or self_play_games<2 or self_play_games%2 or sac_updates<33 or workers<1:
            raise ValueError('Positive cycles/epochs/workers, even games >=2 and SAC updates >=33 required')
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True,exist_ok=True)
        if (self.output/'protocol.json').exists():
            raise FileExistsError('Choose a new run output directory; results are not overwritten')
        source_config = json.loads(Path(config_path).read_text(encoding='utf-8'))
        self.config = TrainingConfig(**source_config,
            length_config_path=str(self.output/'training_lengths.json'))
        if self.config.evolution_top_k<2:
            raise ValueError('Elite self-play requires at least two selected agents')
        self.dataset = CHESS_ROOT/'baseline_small/dataset.json'
        self.rows,self.groups,self.cached = load_splits(self.dataset)
        self.cycles,self.epochs,self.self_play_games,self.sac_updates = cycles,puzzle_epochs,self_play_games,sac_updates
        self.seed = seed
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        initial = create_session(copy.deepcopy(self.config))
        save_checkpoint(initial,self.output/'initial_agent.pt')
        self.search = ModuleESP(initial,self.config,seed)
        self.evaluator = ParallelEvaluator(self.config,self.dataset,workers,seed)
        self.summaries = []
        self.protocol = dict(date='2026-11-06',config=source_config,cycles=cycles,
            population_size=self.config.subpopulation_size*self.config.collaboration_trials,
            retained=self.config.evolution_top_k,puzzle_epochs=puzzle_epochs,
            self_play_games_per_selected_agent=self_play_games,sac_updates_per_selected_agent=sac_updates,
            sac_critic_warmup=self.config.sac_critic_warmup,
            sac_min_actor_updates=self.config.sac_min_actor_updates,
            update_budget_policy='requested updates plus cumulative actor floor after critic warmup',
            workers=workers,seed=seed,representation=rules.REPRESENTATION_VERSION,
            dataset_sha256=hashlib.sha256(self.dataset.read_bytes()).hexdigest(),
            split_counts={s:sum(r['split']==s for r in self.rows) for s in self.groups},
            split_groups={s:sorted(g) for s,g in self.groups.items()},
            fitness=self.evaluator.protocol,
            training_selection='validation puzzle accuracy, then validation CE; test never used',
            inheritance='modulewise mean of trained collaborators, reassemble identical teams before fitness',
            evolution='Lamarckian modular ESP variant; uniform crossover and Gaussian mutation',
            retention='current evaluated population top-k only; low-ranked complete agents discarded',
            self_play='selected agents paired cyclically, frozen opponents per pair; fresh SAC/replay each cycle',
            test='evaluate final validation-selected rank 1 once after all cycles; historical split, not new benchmark')
        write_json(self.output/'protocol.json',self.protocol)
        self.progress('initialized')

    def progress(self,stage,**extra):
        write_json(self.output/'progress.json',dict(stage=stage,completed_cycles=len(self.summaries),
                                                   requested_cycles=self.cycles,**extra))

    @classmethod
    def resume(cls,output,cycles=None,workers=None):
        """Resume at a committed generation boundary, never mid self-play round."""
        result = cls.__new__(cls)
        result.metric_evaluator=None  # Reattach the same frozen protocol explicitly after resume.
        result.output = Path(output).resolve()
        result.protocol = json.loads((result.output/'protocol.json').read_text(encoding='utf-8'))
        result.search = ModuleESP.load(result.output/'population.pt')
        result.config = replace(result.search.config,
            length_config_path=str(result.output/'training_lengths.json'))
        result.search.config = result.config
        result.cycles = result.protocol['cycles'] if cycles is None else cycles
        if type(result.cycles)is not int or result.cycles < result.protocol['cycles']:
            raise ValueError('Cannot shorten the frozen protocol cycle budget to unlock test early')
        if (result.output/'final_test.json').exists() and result.cycles > result.search.generation:
            raise ValueError('Test has already been evaluated; start a new experiment before further training')
        result.summaries = json.loads((result.output/'cycles.json').read_text(encoding='utf-8'))
        if len(result.summaries)!=result.search.generation:
            raise ValueError('Archive and completed cycle summaries disagree')
        if result.cycles<result.search.generation:
            raise ValueError('Target cycles precede the saved generation')
        result.dataset = CHESS_ROOT/'baseline_small/dataset.json'
        if hashlib.sha256(result.dataset.read_bytes()).hexdigest()!=result.protocol['dataset_sha256']:
            raise ValueError('Dataset changed since the saved run')
        result.rows,result.groups,result.cached = load_splits(result.dataset)
        result.epochs = result.protocol['puzzle_epochs']
        result.self_play_games = result.protocol['self_play_games_per_selected_agent']
        result.sac_updates = result.protocol['sac_updates_per_selected_agent']
        result.seed = result.protocol['seed']
        result.evaluator = ParallelEvaluator(result.config,result.dataset,
            result.protocol['workers'] if workers is None else workers,result.seed)
        if result.evaluator.protocol!=result.protocol['fitness']:
            raise ValueError('Fitness protocol changed since the saved run')
        torch.set_num_threads(1)
        return result

    def prepare(self,agents,teams):
        cycle = self.search.generation+1
        torch.manual_seed(self.seed+cycle*10000)
        before_hashes = [state_hash(a.state_dict()) for a in agents]
        training = []
        for i,agent in enumerate(agents):
            self.progress('puzzle_training',cycle=cycle,agent=i+1,population=len(agents))
            log = train_puzzles(agent,self.cached['train'],self.cached['validation'],self.config,
                                self.epochs,self.seed+cycle*1000+i)
            training.append(dict(candidate=i,**log))
            print(f'PUZZLE cycle={cycle} agent={i+1}/{len(agents)} val_top1={log["after"]["top1"]:.4f} best_epoch={log["best_epoch"]}',flush=True)
        accuracy = [puzzle_accuracy(a,self.evaluator.puzzles) for a in agents]
        chosen = sorted(range(len(agents)),key=lambda i:(-accuracy[i]['puzzle_accuracy'],
                            training[i]['after']['cross_entropy'],i))[:self.config.evolution_top_k]
        learners = []
        for i in chosen:
            session = create_session(copy.deepcopy(self.config))
            session.agent.load_state_dict(agents[i].state_dict())
            learners.append(DiscreteSAC(session,seed=self.seed+cycle*100+i))
        selfplay = []
        # Even elite counts: pair each elite once. Odd counts: ring, with each
        # elite receiving two frozen-opponent rounds and a recorded extra budget.
        pairs = ([(i,i+1) for i in range(0,len(chosen),2)] if len(chosen)%2==0 else
                 [(i,(i+1)%len(chosen)) for i in range(len(chosen))])
        for pair_index,(a,b) in enumerate(pairs):
            self.progress('elite_self_play',cycle=cycle,pair=pair_index+1,pairs=len(pairs))
            print(f'SELF_PLAY cycle={cycle} candidates={chosen[a]},{chosen[b]}',flush=True)
            frozen_hashes = [state_hash(learners[x].actor.state_dict()) for x in (a,b)]
            result = train_round([learners[a],learners[b]],self.self_play_games,self.sac_updates,
                                  seed=self.seed+cycle*1000+pair_index*100)
            for row in result['games']:
                row['candidate'] = chosen[(a,b)[row['learner']]]
            selfplay.append(dict(pair=[chosen[a],chosen[b]],before_hashes=frozen_hashes,**result))
            write_json(self.output/'self_play_latest.json',selfplay)
        for i,learner in zip(chosen,learners):
            agents[i].load_state_dict(learner.actor.state_dict())
        self.progress('population_fitness',cycle=cycle,
                      physical_games=len(agents)*self.config.fitness_self_play_games//2)
        result = dict(puzzle_training=training,validation_puzzles_before_self_play=accuracy,
                      self_play_candidates=chosen,self_play=selfplay,
                      changed_by_training=[i for i,a in enumerate(agents)
                                           if before_hashes[i]!=state_hash(a.state_dict())],
                      actor_updates=[dict(candidate=i,updates=l.updates,policy_version=l.session.policy_version,**l.training_state())
                                     for i,l in zip(chosen,learners)])
        write_json(self.output/f'cycle_{cycle:02d}_training.json',result)
        return result


    def run_cycle(self):
        if len(self.summaries)>=self.cycles:
            raise ValueError('All configured cycles already finished')
        start = time.monotonic()
        payload = self.search.generation_step(self.evaluator,self.output/'population.pt',prepare=self.prepare)
        number = payload['generation']+1
        summary = dict(cycle=number,seconds=time.monotonic()-start,
            population=len(payload['records']),retained=len(payload['top_agents']),
            discarded=len(payload['records'])-len(payload['top_agents']),
            physical_fitness_games=len(payload['games']),
            self_play_training_games=sum(len(p['games']) for p in payload['preparation']['self_play']),
            puzzle_trained_agents=len(payload['preparation']['puzzle_training']),
            self_play_candidates=payload['preparation']['self_play_candidates'],
            records=payload['records'],credits=payload['credits'],burst=payload['burst'],
            behavior_diagnostics=payload['behavior_diagnostics'],parent_preserved=payload['parent_preserved'],
            top_agents=[{k:v for k,v in x.items() if k!='model_state_dict'} for x in payload['top_agents']])
        self.summaries.append(summary)
        counters=payload['preparation']['actor_updates']
        summary['training_metrics']=dict(
            environment_steps=sum(r['environment_steps'] for r in counters),
            actor_updates=sum(r['actor_updates'] for r in counters),
            critic_updates=sum(r['critic_updates'] for r in counters),
            training_seconds=sum(r['training_seconds'] for r in counters)+sum(
                r['curve'][-1]['training_seconds'] if r['curve'] else 0.
                for r in payload['preparation']['puzzle_training']))
        if self.metric_evaluator is not None:
            best=load_top_agent(self.output/'population.pt',1)
            summary['fixed_evaluation']=self.metric_evaluator.evaluate(best.agent)
        write_json(self.output/f'cycle_{number:02d}.json',summary)
        write_json(self.output/'cycles.json',self.summaries)
        write_json(self.output/'games_latest.json',payload['games'])
        # Keep exactly the current top-k standalone agents, atomically replace
        # ranks; no low-fitness complete actor checkpoints are written.
        for rank,elite in enumerate(payload['top_agents'],1):
            restored = load_top_agent(self.output/'population.pt',rank)
            save_checkpoint(restored,self.output/f'elite_{rank:02d}.pt')
            assert state_hash(restored.agent.state_dict())==elite['state_hash']
        self.progress('cycle_complete',cycle=number,top_fitness=summary['top_agents'][0]['fitness_record']['fitness'])
        print(f'CYCLE {number}/{self.cycles} complete: population={summary["population"]}, retained={summary["retained"]}, discarded={summary["discarded"]}',flush=True)
        return summary

    def final_test(self):
        if len(self.summaries)!=self.cycles:
            raise ValueError('Test is locked until all configured cycles complete')
        destination = self.output/'final_test.json'
        if destination.exists():
            return json.loads(destination.read_text(encoding='utf-8'))
        best = load_top_agent(self.output/'population.pt',1)
        baseline = session_from_checkpoint(self.output/'initial_agent.pt')
        test = [cache_row(r) for r in self.rows if r['split']=='test']
        result = dict(initial=evaluate(baseline.agent,test),final=evaluate(best.agent,test),
            rank=1,selection='final-generation validation fitness only',
            caveat='historical puzzle test split; repeated project experiments, not a fresh independent benchmark',
            state_hash=state_hash(best.agent.state_dict()),test_ids=[x['row']['id'] for x in test])
        write_json(destination,result)
        self.progress('complete',final_test=destination.name)
        return result


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--fitness-worker',nargs=4,metavar=('INPUT','OUTPUT','INDEX','COUNT'))
    args = parser.parse_args()
    if args.fitness_worker:
        source,destination,index,count = args.fitness_worker
        fitness_worker(source,destination,int(index),int(count))
