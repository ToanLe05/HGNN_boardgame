"""Export machine-readable logs, HTML and publication-style Matplotlib figures."""
import csv,html,json,os,hashlib
from pathlib import Path

def write_json(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
 tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

def csv_rows(path,rows):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if not rows:path.write_text('');return
 names=list(dict.fromkeys(k for row in rows for k in row))
 with path.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=names);w.writeheader()
  for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})

def plotting():
 os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'outputs'/'cache'/'matplotlib'))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 return plt

def html_table(rows,columns):
 if not rows:return '<p>N/A</p>'
 def cell(value):
  if value is None:return 'N/A'
  if isinstance(value,float):return f'{value:.5g}'
  return str(value)
 return '<table border="1" cellpadding="6" style="border-collapse:collapse"><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in columns)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(cell(row.get(k)))+'</td>' for k in columns)+'</tr>' for row in rows)+'</tbody></table>'

def score_intervals(ax, rows):
 """Draw asymmetric CIs only for observed scores with available intervals."""
 for i,row in enumerate(rows):
  interval=row.get('score_interval');value=row.get('score')
  if value is not None and interval is not None:
   # Percentile intervals can exclude the point estimate in tiny samples.
   ax.vlines(i,interval[0],interval[1],color='black');ax.hlines(interval,[i-.08]*2,[i+.08]*2,color='black')


def extra_run_plots(folder, report, settings):
 plt=plotting();images=[];fig,axes=plt.subplots(2,3,figsize=(15,8));axes=axes.ravel()
 history=report.get('supervised',{}).get('history',[])
 for ax,key,title in zip(axes[:3],('accuracy','loss','value_mae'),('Validation accuracy','Weighted validation loss','Validation value MAE')):
  valid=[r for r in history if r.get(key) is not None]
  ax.plot([r['epoch'] for r in valid],[r[key] for r in valid],marker='o');ax.set_title(title);ax.set_xlabel('Epoch')
 points=report.get('learning_points',[])
 for ax,axis in zip(axes[3:5],('environment_steps','training_seconds')):
  valid=[r for r in points if r['evaluation']['score'] is not None]
  ax.plot([r[axis] for r in valid],[r['evaluation']['score'] for r in valid],marker='o');ax.set_title('Fixed initial opponent / '+axis);ax.set_ylim(0,1)
 for key in ('q_loss','actor_loss','policy_entropy','normalized_entropy','kl_to_prior'):
  valid=[(i,r['diagnostic_summary'][key]['mean']) for i,r in enumerate(report.get('self_play',[])) if key in r.get('diagnostic_summary',{})]
  if valid:axes[5].plot([x for x,y in valid],[y for x,y in valid],label=key)
 axes[5].set_title('Mean diagnostics across updates (sampled batches)')
 if axes[5].lines:axes[5].legend(fontsize=7)
 for ax in axes:ax.grid(alpha=.2)
 fig.tight_layout()
 for fmt in settings['formats']:
  name='evaluation_metrics.'+fmt;fig.savefig(folder/name,dpi=settings['dpi'],bbox_inches='tight');images.append(name)
 plt.close(fig);return images


def export_run(folder,report,settings):
 folder=Path(folder)
 data=report.get('data',{});manifest=Path(data['path']).parent/'manifest.json' if data.get('path') else None
 if data.get('status')=='loaded' and manifest is not None and manifest.is_file():
  try:
   raw=manifest.read_bytes();metadata=json.loads(raw);kinds=sorted({f.get('kind','unspecified') for f in metadata.get('files',[]) if isinstance(f,dict) and f.get('kind') not in ('reference','license','listing')})
   data['source_manifest']=dict(path=str(manifest),sha256=hashlib.sha256(raw).hexdigest(),source_kinds=kinds,source_repository=metadata.get('source_repository'),source_license=metadata.get('source_license'))
  except (ValueError,TypeError):data['source_manifest_note']='Optional manifest could not be summarized'
 events_path=folder/'events.jsonl'
 events=[json.loads(s) for s in events_path.read_text(encoding='utf-8').splitlines() if s.strip()] if events_path.exists() else json.loads((folder/'events.json').read_text(encoding='utf-8')) if (folder/'events.json').exists() else []
 write_json(folder/'report.json',report);csv_rows(folder/'events.csv',events)
 history=report.get('supervised',{}).get('history',[]);csv_rows(folder/'supervised.csv',history)
 tests=report.get('tests',[]);csv_rows(folder/'tests.csv',tests);csv_rows(folder/'fitness.csv',report.get('fitness',[]));csv_rows(folder/'self_play.csv',report.get('self_play',[]))
 heldout=[dict(model=model,**value) for model,value in report.get('heldout',{}).items() if value is not None]
 csv_rows(folder/'heldout.csv',heldout)
 fitness_rows=[dict({k:v for k,v in row.items() if k!='validation'},**{'validation_'+k:v for k,v in (row.get('validation') or {}).items()}) for row in report.get('fitness',[])]
 csv_rows(folder/'fitness_validation.csv',fitness_rows)
 csv_rows(folder/'training_budget.csv',[report['training_budget']] if report.get('training_budget') else [])
 csv_rows(folder/'learning_summary.csv',[dict(value,axis=axis) for axis,value in report.get('learning_curve',{}).items() if axis in ('environment_steps','training_seconds') and isinstance(value,dict)])
 csv_rows(folder/'collection_by_learner.csv',[dict(generation=r['generation'],round=r['round'],id=r['id'],scope=r.get('collection_scope'),**r['collection']) for r in report.get('self_play',[]) if r.get('collection')])
 csv_rows(folder/'learning_curve.csv',[{**{k:v for k,v in point.items() if k!='evaluation'},**{('evaluation_'+k if k in point else k):v for k,v in point['evaluation'].items()}} for point in report.get('learning_points',[])])
 csv_rows(folder/'collection.csv',[report['collection']] if report.get('collection') else [])
 csv_rows(folder/'variation.csv',[dict(generation=a['generation'],**child) for a in report.get('variation',[]) for child in a.get('children',[])])
 csv_rows(folder/'sac_diagnostics.csv',[dict(generation=r['generation'],round=r['round'],id=r['id'],metric=k,**v) for r in report.get('self_play',[]) for k,v in r.get('diagnostic_summary',{}).items()])
 images=[]
 if settings['plots']:
  plt=plotting();fig,axes=plt.subplots(2,3,figsize=(15,8));axes=axes.ravel()
  for key,label in [('cross_entropy','Validation CE'),('value_mse','Validation value MSE')]:
   valid=[h for h in history if h.get(key) is not None]
   axes[0 if key=='cross_entropy' else 1].plot([h['epoch'] for h in valid],[h[key] for h in valid],marker='o',label=label)
  axes[0].set_title('Supervised validation CE');axes[1].set_title('Supervised validation value error')
  fitness=report.get('fitness',[])
  for model in sorted({r['id'] for r in fitness}):
   rows=[r for r in fitness if r['id']==model and r.get('fitness') is not None]
   axes[2].plot([r['generation'] for r in rows],[r['fitness'] for r in rows],marker='.',alpha=.6)
  axes[2].set_title('Evolution fitness (validation + games)')
  rl=report.get('self_play',[])
  for identifier in sorted({r['id'] for r in rl}):
   xs=[i for i,r in enumerate(rl) if r['id']==identifier];selected=[rl[i] for i in xs]
   axes[3].plot(xs,[r.get('actor_updates',0) for r in selected],marker='o',label=identifier+' actor')
   axes[3].plot(xs,[r.get('critic_updates',0) for r in selected],linestyle='--',marker='x',label=identifier+' critic')
  if rl:axes[3].legend(fontsize=7)
  axes[3].set_title('Cumulative SAC updates per learner')
  if tests:
   labels=[r['model']+' / '+r['baseline'] for r in tests];xs=list(range(len(tests)))
   axes[4].bar(xs,[r['score'] or 0 for r in tests]);axes[4].set_xticks(xs,labels,rotation=75,ha='right');axes[4].set_ylim(0,1);axes[4].set_title('Completed-game scores; missing score shown hollow')
   for patch,r in zip(axes[4].patches,tests):
    if r['score'] is None:patch.set_fill(False)
   score_intervals(axes[4],tests)
   axes[5].bar(xs,[r['completed'] for r in tests],label='completed');axes[5].bar(xs,[r['truncated'] for r in tests],bottom=[r['completed'] for r in tests],label='truncated');axes[5].set_xticks(xs,labels,rotation=75,ha='right');axes[5].legend();axes[5].set_title('Test completion evidence')
  if not history:
   for ax in axes[:2]:ax.text(.5,.5,'Supervised '+report.get('supervised',{}).get('status','unavailable'),transform=ax.transAxes,ha='center',va='center',color='gray')
  elif not any(h.get('value_mse') is not None for h in history):axes[1].text(.5,.5,'No value labels',transform=axes[1].transAxes,ha='center',color='gray')
  if not tests:
   for ax in axes[4:]:ax.text(.5,.5,'Tests in suite comparison reports' if not report['config']['test']['enabled'] else 'No baseline tests',transform=ax.transAxes,ha='center',color='gray',fontsize=9)
  for ax in axes:ax.grid(alpha=.2)
  cfg=report['config'];phase='frozen-model test' if cfg['initial_checkpoint'] and not any(cfg[k]['enabled'] for k in ('supervised','self_play','evolution')) else 'warm-start run' if cfg['initial_checkpoint'] else 'initialized-model run'
  fig.suptitle(report['game']+' — '+report['status']+' — '+phase);fig.tight_layout()
  for fmt in settings['formats']:
   name='training_evolution_test.'+fmt;fig.savefig(folder/name,dpi=settings['dpi'],bbox_inches='tight');images.append(name)
  plt.close(fig)
  fig,axes=plt.subplots(2,2,figsize=(12,7));axes=axes.ravel();variation=report.get('variation',[])
  for audit in variation:
   children=audit['children'];generation=audit['generation']
   if children:
    axes[0].scatter([generation]*len(children),[c['sigma'] for c in children],alpha=.6)
    axes[1].scatter([generation]*len(children),[c['mutated_elements']/max(1,c['eligible_elements']) for c in children],alpha=.6)
   probes=audit.get('behavior',{}).get('records',[])
   for r in probes:
    if r['kl_from_reference'] is not None:axes[2].scatter(generation,r['kl_from_reference'],alpha=.6)
  rl=report.get('self_play',[])
  axes[3].plot(range(len(rl)),[r.get('diagnostic_summary',{}).get('normalized_entropy',{}).get('mean',r.get('normalized_entropy')) for r in rl],marker='.')
  for ax,title in zip(axes,('Mutation sigma','Fraction of mutated elements','Offspring policy KL from first parent (validation)','SAC normalized entropy (mean across sampled updates)')):ax.set_title(title);ax.grid(alpha=.2)
  fig.tight_layout()
  for fmt in settings['formats']:
   name='genetic_and_policy_diagnostics.'+fmt;fig.savefig(folder/name,dpi=settings['dpi'],bbox_inches='tight');images.append(name)
  plt.close(fig)
 if settings['plots']:images.extend(extra_run_plots(folder,report,settings))
 body='<h1>'+html.escape(report['game'])+' experiment</h1><p>Status: '+html.escape(report['status'])+'</p>'
 body+='<p>Selection uses validation/fitness games. Held-out test is evaluated only after selection; null means unavailable. Truncations are never draws.</p>'
 for name in images:
  if name.endswith(('.png','.svg')):body+='<img style="max-width:100%" src="'+name+'">'
 body+='<h2>Data and stages</h2><pre>'+html.escape(json.dumps(dict(data=report.get('data'),supervised_status=report.get('supervised',{}).get('status')),ensure_ascii=False,indent=2))+'</pre>'
 body+='<h2>Supervised validation</h2>'+html_table(history,['epoch','accuracy','cross_entropy','value_mse','value_mae','value_labels','loss','updates','seconds'])
 body+='<p>Restored best epoch: '+html.escape(str(report.get('supervised',{}).get('best_epoch')))+'; curves monitor a frozen initial opponent, never used for selection.</p>'
 body+='<h2>Held-out supervised test</h2>'+html_table(heldout,['model','positions','accuracy','cross_entropy','value_mse','value_mae','value_labels','loss'])
 body+='<h2>Self-play collection (physical games)</h2>'+html_table([report.get('collection',{})],['scheduled','completed','truncated','p1_wins','p2_wins','draws','completion_rate','truncation_rate','environment_steps','seconds'])
 body+='<h2>Population fitness (changing opponents)</h2>'+html_table(fitness_rows,['id','generation','fitness','score','draw_score','wins','draws','losses','scheduled','completed','truncated','completion_rate','validation_accuracy','validation_cross_entropy','validation_value_mse','validation_value_mae','validation_loss'])
 body+='<h2>SAC update summaries</h2>'+html_table([dict(generation=r['generation'],round=r['round'],id=r['id'],metric=k,**v) for r in report.get('self_play',[]) for k,v in r.get('diagnostic_summary',{}).items()],['generation','round','id','metric','mean','min','max','count'])
 body+='<h2>Learning efficiency and actual budgets</h2><pre>'+html.escape(json.dumps(dict(curve=report.get('learning_curve'),budget=report.get('training_budget')),indent=2))+'</pre>'
 body+='<h2>Fixed-baseline tests</h2>'+html_table(tests,['model','baseline','wins','draws','losses','truncated','score','score_interval','confidence','completion_rate','scheduled','completed','p1_games','p2_games','mean_plies','seconds'])
 body+='<details><summary>Resolved configuration and complete results</summary><pre>'+html.escape(json.dumps(report,ensure_ascii=False,indent=2))+'</pre></details>'
 (folder/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Boardgame experiment</title>'+body,encoding='utf-8')
 return images

def export_suite(folder,report,settings=None):
 settings=dict(plots=True,dpi=140,formats=['png','svg'],comparisons_per_page=12,annotate_heatmap=True,**{}) if settings is None else dict({'plots':True,'dpi':140,'formats':['png','svg'],'comparisons_per_page':12,'annotate_heatmap':True},**settings)
 folder=Path(folder);write_json(folder/'suite-report.json',report);rows=report.get('comparisons',[]);csv_rows(folder/'cross_game_results.csv',rows);csv_rows(folder/'all_tests.csv',report.get('all_tests',[]));csv_rows(folder/'transfer_metrics.csv',report.get('transfer_metrics',[]));csv_rows(folder/'forgetting.csv',report.get('forgetting',[]));images=[]
 if rows and settings['plots']:
  import numpy as np
  plt=plotting();page_size=settings['comparisons_per_page']
  if type(page_size)is not int or page_size<1:raise ValueError('comparisons_per_page must be positive')
  for start in range(0,len(rows),page_size):
   page=rows[start:start+page_size];fig,axes=plt.subplots(1,2,figsize=(max(14,len(page)*1.1),6))
   labels=[]
   for r in page:
    provenance='local teacher' if r.get('data',{}).get('status')=='generated_teacher' else 'engine records' if 'engine_game' in r.get('data',{}).get('source_manifest',{}).get('source_kinds',[]) else 'recorded data'
    label=r['source']+'#'+str(r.get('source_elite',1))+'→'+r['target']+' '+r['mode']
    if 'replicate_seed' in r:label+=' seed='+str(r['replicate_seed'])
    labels.append(label+'\n['+provenance+']')
   values=[r.get('score') for r in page];ces=[(r.get('heldout') or {}).get('cross_entropy') for r in page]
   for ax,data,title in ((axes[0],values,'Completed-game score'),(axes[1],ces,'Held-out CE; compare within a target')):
    ax.bar(range(len(page)),[v or 0 for v in data]);ax.set_title(title);ax.set_xticks(range(len(page)),labels,rotation=70,ha='right');ax.grid(axis='y',alpha=.2)
    for patch,value in zip(ax.patches,data):
     if value is None:patch.set_fill(False);ax.annotate('N/A',(patch.get_x()+patch.get_width()/2,0),ha='center',va='bottom',fontsize=8)
   score_intervals(axes[0],page)
   axes[0].set_ylim(0,1);fig.tight_layout();stem='cross_game_comparison' if start==0 else f'cross_game_comparison_page_{start//page_size+1:03d}'
   for fmt in settings['formats']:
    name=stem+'.'+fmt;fig.savefig(folder/name,dpi=settings['dpi'],bbox_inches='tight')
    if fmt in ('png','svg'):images.append(name)
   plt.close(fig)
  sources=sorted({r['source'] for r in rows});targets=sorted({r['target'] for r in rows});modes=list(dict.fromkeys(r['mode'] for r in rows))
  fig,axes=plt.subplots(1,len(modes),figsize=(max(6,5*len(modes)),max(4,.45*len(sources)+2.5)),squeeze=False)
  teacher_targets={r['target'] for r in rows if r.get('data',{}).get('status')=='generated_teacher'}
  for mode,ax in zip(modes,axes[0]):
   matrix=np.full((len(sources),len(targets)),np.nan)
   for a,source in enumerate(sources):
    for b,target in enumerate(targets):
     subset=[r for r in rows if r['source']==source and r['target']==target and r['mode']==mode and r.get('score') is not None]
     if subset:matrix[a,b]=sum(r['score'] for r in subset)/len(subset)
   color=ax.imshow(np.ma.masked_invalid(matrix),vmin=0,vmax=1,cmap='viridis',aspect='auto');ax.set_title(mode);ax.set_xticks(range(len(targets)),[t+('*' if t in teacher_targets else '') for t in targets],rotation=70,ha='right');ax.set_yticks(range(len(sources)),sources)
   if settings['annotate_heatmap'] and len(sources)*len(targets)<=400:
    for a in range(len(sources)):
     for b in range(len(targets)):
      ax.text(b,a,'N/A' if np.isnan(matrix[a,b]) else f'{matrix[a,b]:.2f}',ha='center',va='center',fontsize=7,color='black' if np.isnan(matrix[a,b]) or matrix[a,b]>.5 else 'white')
   fig.colorbar(color,ax=ax,fraction=.045)
  fig.suptitle('Mean score across selected elites/seeds; * target uses locally generated teacher data');fig.tight_layout()
  for fmt in settings['formats']:
   name='cross_game_heatmaps.'+fmt;fig.savefig(folder/name,dpi=settings['dpi'],bbox_inches='tight')
   if fmt in ('png','svg'):images.append(name)
  plt.close(fig)
 body='<!doctype html><meta charset="utf-8"><h1>Multi-game experiments</h1>'
 body+='<p>Per-arm pages retain every source elite and replicate. Heatmaps average available completed-game scores; N/A is not zero. See CSV/config for data provenance, completion rates and actual learning budgets.</p>'
 for stem in dict.fromkeys(Path(n).stem for n in images):
  name=next(n for n in images if Path(n).stem==stem)
  body+='<img style="max-width:100%" src="'+name+'">'
 body+=html_table(rows,['source','target','source_elite','replicate_seed','mode','status','score','score_interval','confidence','completion_rate','completed','scheduled','truncated','p1_games','p2_games','mean_plies','supervised_epochs','best_epoch','supervised_updates','sac_actor_updates','sac_critic_updates','environment_steps','training_seconds','evaluation_seconds','evaluation_environment_steps','seconds'])
 body+='<h2>Transfer vs scratch</h2>'+html_table(report.get('transfer_metrics',[]),['source','target','source_elite','status','zero_shot_delta','fine_tune_score_delta','observed_fine_tune_score_delta','auc_delta','normalized_auc_delta','budget_match','reason','auc_reason'])
 body+='<h2>Forgetting on source</h2>'+html_table(report.get('forgetting',[]),['source','target','source_elite','status','score_before','score_after','forgetting','retained_delta','reason'])
 body+='<h2>All model/baseline tests</h2>'+html_table(report.get('all_tests',[]),['source','target','mode','model','baseline','score','score_interval','completion_rate','truncated'])
 body+='<details><summary>Configuration and complete results</summary><pre>'+html.escape(json.dumps(report,ensure_ascii=False,indent=2))+'</pre></details>'
 (folder/'suite-report.html').write_text(body,encoding='utf-8')
