"""Bounded supervised/SAC/evolution pipeline with held-out final evaluation.

Every saved elite is evaluated under a recorded validation/match protocol.
Truncation is explicit; completed-game rewards are never invented.
"""
from pathlib import Path
from collections import Counter
import copy,datetime,hashlib,json,random,time
import torch
from .config import configuration
from .adapters import Adapter,module
from .universal import make_core,save_core,load_core
from .learning import supervised,evaluate,play,learner,save_learner
from .evolution import reproduce,variation
from .reporting import write_json
from hgnn_boardgame.population import state_hash
from hgnn_boardgame.metrics import match_summary

def generated_rows(adapter,cfg,path):
    settings=cfg['data'];rng=random.Random(cfg['seed']);rows=[];seen={}
    teacher=module(adapter.game,'engine').SearchTeacher(settings['teacher_depth'],settings['teacher_max_nodes'])
    for group in range(max(6,settings['teacher_rollouts'])):
        b=adapter.board();partition='train' if group<max(6,settings['teacher_rollouts'])-2 else 'validation' if group==max(6,settings['teacher_rollouts'])-2 else 'test'
        for _ in range(settings['teacher_warmup_plies']+group%5):
            if adapter.outcome(b) is not None:break
            adapter.push(b,rng.choice(adapter.legal_names(b)))
        for index in range(settings['teacher_positions_per_rollout']):
            if adapter.outcome(b) is not None:break
            key=repr(b.position_key())
            if key not in seen or seen[key]==partition:
                label=teacher.label(b);rows.append(dict(game_id='generated-rollout-'+str(group),split=partition,kind='generated_teacher',
                    observation=adapter.snapshot(b),target=label['target'],value=label.get('value'),
                    source='Locally generated bounded teacher, not public human/puzzle data',teacher=label))
                seen[key]=partition
            adapter.push(b,rng.choice(adapter.legal_names(b)))
    if not all(any(r['split']==s for r in rows) for s in ('train','validation','test')):raise ValueError('Generated teacher positions did not yield three independent nonempty splits')
    write_json(path,rows);return rows

def load_data(adapter,cfg,folder):
    settings=cfg['data'];path=Path(settings['rows'] or settings['segments']);status='public_data';provenance='Attributed source corpus; source metadata retained'
    default_segments=Path(__file__).resolve().parents[1]/'Data'/adapter.game/'segments.jsonl'
    prepared_rows=default_segments.with_name('rows.jsonl')
    if settings['rows'] is None and path==default_segments and (not path.is_file() or path.stat().st_size==0) and prepared_rows.is_file() and prepared_rows.stat().st_size:
        path=prepared_rows
    if path.is_file() and path.stat().st_size > 0:
        text=path.read_text(encoding='utf-8');raw=json.loads(text) if text.lstrip().startswith('[') else [json.loads(l) for l in text.splitlines() if l.strip()]
        rows=list(module(adapter.game,'real_data').load_rows(path)) if raw and 'reference_plies' in raw[0] else raw
    elif settings['missing_policy']=='generate_teacher':
        path=folder/'generated_teacher.json';rows=generated_rows(adapter,cfg,path);status='generated_teacher';provenance='Locally generated teacher data, not public records; grouped by source rollout'
    elif settings['missing_policy']=='error':raise FileNotFoundError(path)
    else:rows=[];status='unavailable';provenance='Missing source data; no replacement labels generated'
    counts=Counter();filtered=[]
    for row in rows:
        split=row['split'];kind=(split,row.get('kind','unknown'))
        if settings['max_rows_per_split'] is not None and counts[split]>=settings['max_rows_per_split']:continue
        if settings['max_per_kind'] is not None and counts[kind]>=settings['max_per_kind']:continue
        counts[split]+=1;counts[kind]+=1;filtered.append(row)
    # Test tensors are not encoded until the final selected actors have frozen.
    samples=[adapter.cache_row(row) for row in filtered if row['split']!='test']
    info=dict(status=status,path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None,
              counts={s:sum(r['split']==s for r in filtered) for s in ('train','validation','test')},provenance=provenance)
    return filtered,samples,info

def matches(adapter,core,opponent,count,max_plies,temperature,seed,baseline_temperature=None,openings=None):
    records=[]
    openings=openings or [adapter.snapshot(adapter.board())]
    for index in range(count):
        seat=index%2==0;opening=openings[(index//2)%len(openings)]
        p1,p2=(core,opponent) if seat else (opponent,core)
        opponent_temp=temperature if baseline_temperature is None else baseline_temperature
        g=play(adapter,p1,p2,max_plies=max_plies,temperature=temperature if seat else opponent_temp,baseline_temperature=opponent_temp if seat else temperature,seed=seed+index//2,board=opening)
        reward=None if not g['finished'] else 0 if g['winner'] is None else 1 if g['winner']==seat else -1
        records.append(dict(reward=reward,seat=seat,opponent='fixed',opening=json.dumps(opening,sort_keys=True),environment_steps=g['environment_steps'],game={k:v for k,v in g.items() if k!='rows'}))
    return records

def run_game(game,overrides=None,*,initial_core=None):
    cfg=configuration(game,overrides);torch.set_num_threads(cfg['threads']);torch.manual_seed(cfg['seed'])
    folder=Path(cfg['output']) if cfg['output'] else Path(__file__).resolve().parents[1]/'outputs'/'experiments'/(game+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'protocol.json').exists():raise FileExistsError('Choose a fresh output directory')
    write_json(folder/'protocol.json',cfg);adapter=Adapter(game,cfg['board'],cfg['data']['encoding_cache_size'])
    events=[]
    def emit(kind,value):events.append(dict(event=kind,**value));write_json(folder/'events.json',events)
    if initial_core is not None:core=copy.deepcopy(initial_core)
    elif cfg['initial_checkpoint']:core,_=load_core(cfg['initial_checkpoint'],cfg['device'])
    else:core=make_core(cfg['network'],cfg['device'])
    initial=copy.deepcopy(core);save_core(initial,folder/'initial.pt',game=game,stage='initial')
    rows,samples,data=load_data(adapter,cfg,folder)
    start=time.perf_counter();supervision=supervised(core,adapter,samples,cfg,emit);frozen_supervised=copy.deepcopy(core)
    save_core(core,folder/'supervised.pt',game=game,stage='supervised')
    population=[dict(id='g0-c0',core=core,fitness=0.)]
    if cfg['evolution']['enabled']:
        for i in range(1,cfg['evolution']['population_size']):
            child,_=variation(core,core,cfg['evolution'],torch.Generator().manual_seed(cfg['seed']+i));population.append(dict(id=f'g0-c{i}',core=child,fitness=0.))
    retained=[];variations=[];selfplay=[];fitness_records=[]
    validation=[x for x in samples if x['row']['split']=='validation']
    generations=cfg['evolution']['generations'] if cfg['evolution']['enabled'] else 0
    for generation in range(generations+1):
        opponents=[copy.deepcopy(p['core']).eval().requires_grad_(False) for p in population]
        if cfg['self_play']['enabled']:
            for i,item in enumerate(population):
                l=learner(item['core'],adapter,cfg);opponent=opponents[(i+1)%len(opponents)]
                for round_index in range(cfg['self_play']['rounds_per_generation']):
                    l.buffer.rows.clear()
                    for index in range(cfg['self_play']['games_per_pair']):
                        seat=index%2==0;p1,p2=(item['core'],opponent) if seat else (opponent,item['core'])
                        g=play(adapter,p1,p2,max_plies=cfg['self_play']['max_plies'],temperature=cfg['self_play']['temperature'],seed=cfg['seed']+generation*10000+i*100+index)
                        l.record_collection(g)
                        if g['finished'] and g['rows'][seat]:l.buffer.add_episode(g['rows'][seat]);l.session.completed_games+=1
                    result=l.train_updates(cfg['self_play']['updates_per_round'],cfg['self_play']['batch_size'])
                    selfplay.append(dict(generation=generation,id=item['id'],candidate=item['id'],round=round_index,**result));emit('sac_updates',selfplay[-1])
                if cfg['report']['save_sac']:save_learner(l,folder/(item['id']+'_sac.pt'))
                if cfg['report']['save_replay']:l.buffer.save(folder/(item['id']+'_replay.json.gz'))
        for i,item in enumerate(population):
            score=evaluate(item['core'],adapter,validation,cfg['supervised'])
            record=dict(generation=generation,id=item['id'],candidate=item['id'],validation=score)
            if cfg['evolution']['enabled']:
                e=cfg['evolution'];games=matches(adapter,item['core'],initial,e['fitness_games_per_pair'],e['fitness_max_plies'],e['fitness_temperature'],cfg['seed']+9000)
                summary=match_summary(games,bootstrap_repetitions=0)
                if summary['truncated'] and e['truncation_policy']=='reject_generation':raise RuntimeError('Truncated fitness game; generation not committed')
                if summary['completed']<e['min_completed_games']:raise RuntimeError('Too few completed fitness games')
                accuracy=score['accuracy'] if score else 0.;value_error=(score.get('value_mse') or 0.) if score else 0.
                item['fitness']=e['fitness_policy_weight']*accuracy+e['fitness_score_weight']*(summary['completed_score'] or 0.)-e['fitness_value_weight']*value_error
                record.update(fitness=item['fitness'],matches=summary)
            else:item['fitness']=score['accuracy'] if score else 0.;record['fitness']=item['fitness']
            fitness_records.append(record)
        elites=sorted(population,key=lambda p:(-p['fitness'],p['id']))[:cfg['evolution']['elite_count'] if cfg['evolution']['enabled'] else 1]
        for rank,item in enumerate(elites,1):
            path=folder/f'elite_g{generation:02d}_{rank:02d}.pt';save_core(item['core'],path,game=game,generation=generation,fitness=item['fitness'])
            retained.append(dict(id=f'g{generation:03d}-rank{rank:02d}',candidate_id=item['id'],generation=generation,rank=rank,fitness=item['fitness'],checkpoint=str(path.resolve()),state_hash=state_hash(item['core'].state_dict())))
        if generation<generations:
            population,audit=reproduce(elites,cfg['evolution'],generation=generation+1,seed=cfg['seed']+generation);variations.append(audit)
    test_samples=[adapter.cache_row(r) for r in rows if r['split']=='test'];tests=[];heldout={}
    baselines={'initial':initial,'supervised':frozen_supervised,'random':None}
    for name,path in cfg['test']['baseline_checkpoints'].items():baselines[name]=load_core(path)[0]
    selected=retained if cfg['test']['all_elites'] else retained[-1:]
    for item in selected:
        actor,_=load_core(item['checkpoint'],cfg['device']);heldout[item['id']]=evaluate(actor,adapter,test_samples,cfg['supervised']) if cfg['test']['enabled'] else None
        if not cfg['test']['enabled']:continue
        for name in cfg['test']['baselines']+list(cfg['test']['baseline_checkpoints']):
            t=cfg['test'];games=matches(adapter,actor,baselines[name],t['games_per_baseline'],t['max_plies'],t['temperature'],t['seed'],t['baseline_temperature'],t['openings'])
            tests.append(dict(model=item['id'],baseline=name,**match_summary(games,confidence=t['confidence'],bootstrap_repetitions=t['bootstrap_repetitions'],seed=t['seed']),games=games))
    report=dict(status='completed',game=game,config=cfg,data=data,supervised=supervision,self_play=selfplay,variation=variations,
        elites=retained,fitness=fitness_records,tests=tests,heldout=heldout,seconds=time.perf_counter()-start,
        output=str(folder.resolve()),test_protocol='frozen final actors; both seats; truncations have reward/strict score null')
    write_json(folder/'report.json',report)
    from .reporting import export_run
    export_run(folder,report,cfg['report'])
    return report
