"""Frozen-source zero-shot, target fine-tune and scratch runs on identical target data."""
from pathlib import Path
import copy,datetime,json,time
import torch
from .config import configuration,merge,OUTPUT_ROOT
from .runner import run_game,load_data
from .adapters import Adapter
from .universal import make_core,save_core,load_core
from .reporting import write_json
from hgnn_boardgame.population import state_hash
def run_suite(settings):
    settings=copy.deepcopy(settings)
    destination=settings.get('output')
    folder=(Path(destination) if destination is not None else
            OUTPUT_ROOT/('suite_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    settings['output']=str(folder)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'suite_protocol.json').exists():raise FileExistsError('Choose a fresh suite output directory')
    write_json(folder/'suite_protocol.json',settings);sources={};comparisons=[];datasets={};baseline_paths={};errors=[]
    overrides=settings.get('game_overrides',{});modes=settings.get('modes',['same_game','zero_shot','fine_tune','scratch'])
    for target in settings['test_games']:
        cfg=configuration(target,overrides.get(target,{}));data_dir=folder/'data'/target;data_dir.mkdir(parents=True,exist_ok=True)
        _,_,info=load_data(Adapter(target,cfg['board']),cfg,data_dir);datasets[target]=info
        torch.manual_seed(cfg['seed']);baseline=make_core(cfg['network']);path=data_dir/'fixed_target_initial.pt';save_core(baseline,path,game=target,role='fixed target opponent across all suite arms');baseline_paths[target]=str(path.resolve())
    for source in settings['train_games']:
        cfg=dict(overrides.get(source,{}),output=str(folder/'sources'/source))
        source_report=run_game(source,cfg);sources[source]=source_report
        last=max(e['generation'] for e in source_report['elites']);elites=[e for e in source_report['elites'] if e['generation']==last]
        for elite in elites[:settings.get('models_per_source',1)]:
            trained,_=load_core(elite['checkpoint']);source_hash=state_hash(trained.state_dict())
            for target in settings['test_games']:
                for mode in (['same_game'] if source==target else ['zero_shot','fine_tune','scratch']):
                    if mode not in modes:continue
                    cfg=configuration(target,overrides.get(target,{}));cfg['output']=str(folder/'arms'/source/target/elite['id']/mode)
                    if datasets[target]['sha256'] is not None:cfg['data']['rows']=datasets[target]['path']
                    cfg['test']['baselines']=[];cfg['test']['baseline_checkpoints']={'target_initial':baseline_paths[target]}
                    if mode in ('zero_shot','same_game'):
                        cfg['supervised']['enabled']=False;cfg['self_play']['enabled']=False;cfg['evolution']['enabled']=False
                    elif mode=='fine_tune':cfg=merge(cfg,settings.get('fine_tune_overrides',{}))
                    elif mode=='scratch':cfg=merge(cfg,settings.get('scratch_overrides') or {})
                    if mode in ('zero_shot','fine_tune','same_game'):
                        cfg['network']=dict(trained.network_config,evolved_topology=trained.hgnn1.use_evolved_topology)
                    try:
                        arm=run_game(target,cfg,initial_core=trained if mode!='scratch' else None)
                        final=arm['elites'][-1];summary=arm['tests'][-1] if arm['tests'] else {}
                        unchanged=final['state_hash']==source_hash
                        if mode=='zero_shot' and not unchanged:raise ValueError('Zero-shot weights changed')
                        comparisons.append(dict(source=source,target=target,mode=mode,status='completed',source_elite=elite['id'],replicate_seed=cfg['seed'],
                            source_state_hash=source_hash,final_state_hash=final['state_hash'],zero_shot_weights_unchanged=unchanged if mode=='zero_shot' else None,
                            supervised_epochs=arm['supervised'].get('epochs',0),data=arm['data'],report=arm['output'],**{k:v for k,v in summary.items() if k!='games'}))
                    except Exception as exc:
                        if not settings.get('continue_on_error',True):raise
                        errors.append(dict(source=source,target=target,mode=mode,error=type(exc).__name__+': '+str(exc)))
    report=dict(status='completed' if not errors else 'completed_with_errors',sources=sources,comparisons=comparisons,errors=errors,
                datasets=datasets,comparison_protocol='one frozen target-initial opponent and identical target data for all arms; separate source/target rules')
    write_json(folder/'suite-report.json',report)
    import html
    (folder/'suite-report.html').write_text('<!doctype html><meta charset="utf-8"><h1>Cross-game suite</h1><pre>'+html.escape(json.dumps(report,indent=2))+'</pre>',encoding='utf-8')
    return report
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);args=parser.parse_args();print(json.dumps(run_suite(json.loads(args.config.read_text(encoding='utf-8'))),indent=2))
