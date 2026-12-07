"""Versioned, JSON-serializable experiment configuration; unknown keys fail early."""
import copy,json,math
from pathlib import Path
GAMES=('Chess','Xiangqi','Go','Agon','Checker','Shogi','WatermelonChess','MuTorere','Hex','GameOfY','ScoreFour','Havannah','MiniHexchess','Bizingo','Toono','Qubic')
SELFPLAY_ESP_GAMES = (*GAMES, 'Othello')
PROJECT=Path(__file__).resolve().parents[1]
OUTPUT_ROOT=PROJECT/'outputs'/'boardgame-experiments'
DEFAULTS={
 'seed':1729,'device':'cpu','threads':1,'output':None,'initial_checkpoint':None,
 'board':{},
 'data':{'segments':None,'rows':None,'missing_policy':'skip_supervised','max_rows_per_split':None,'max_per_kind':None,'encoding_cache_size':128,'teacher_rollouts':6,'teacher_positions_per_rollout':4,'teacher_warmup_plies':6,'teacher_depth':1,'teacher_max_nodes':10000},
 'network':{'hidden_dim':64,'hgnn_depth':2,'num_evolved_hyperedges':8,'policy_hidden_dims':[64],
            'value_hidden_dims':[],'dnn_activation':'relu','hgnn_normalization':'symmetric','node_pooling':'masked','evolved_topology':False},
 'supervised':{'enabled':True,'max_epochs':20,'batch_size':16,'learning_rate':.002,'weight_decay':0.,'optimizer_kwargs':{'betas':[.9,.999],'eps':1e-8},'scheduler':'none','scheduler_kwargs':{},'policy_weight':1.,'value_weight':.5,'label_smoothing':0.,'gradient_clip':1.,'patience':5,'min_delta':.0001,'selection_metric':'cross_entropy','freeze':[]},
 'self_play':{'enabled':True,'rounds_per_generation':1,'games_per_pair':2,'max_plies':1000,'temperature':1.,
              'updates_per_round':64,'batch_size':16,'replay_capacity':4096,'critic_warmup':32,'min_actor_updates':32,
              'actor_lr':.0001,'critic_lr':.0003,'actor_optimizer_kwargs':{'betas':[.9,.999],'eps':1e-8,'weight_decay':0.},'critic_optimizer_kwargs':{'betas':[.9,.999],'eps':1e-8,'weight_decay':0.},'gamma':.99,'entropy_alpha':.02,'prior_weight':.2,'target_tau':.01,'huber_beta':1.,'prior_value_weight':.2,'actor_grad_clip':1.,'critic_grad_clip':2.,'freeze':[]},
 'evolution':{'enabled':True,'generations':3,'population_size':4,'elite_count':2,'parent_fraction':1.,'keep_fraction':.5,
              'selection':'tournament','tournament_size':2,'crossover':'uniform','crossover_rate':.9,'parent_a_probability':.5,
              'blend_alpha':.25,'mutation':'gaussian','mutation_rate':.1,'mutation_child_probability':1.,'mutation_sigma':.01,
              'sigma_decay':1.,'sigma_min':.0001,'sigma_max':.2,'weight_clip':None,'hypermutation_fraction':0.,
              'stagnation_patience':5,'burst_multiplier':2.,'topology_bit_flip_rate':0.,'freeze':[],
              'fitness_games_per_pair':2,'fitness_temperature':1.,'fitness_max_plies':1000,'fitness_policy_weight':.5,
              'fitness_score_weight':.5,'fitness_value_weight':0.,'draw_score':.5,'min_completed_games':1,
              'truncation_policy':'reject_generation','diagnostics':True,'diagnostic_positions':32},
 'test':{'enabled':True,'all_elites':True,'games_per_baseline':10,'max_plies':1000,'temperature':0.,'baseline_temperature':0.,
         'baselines':['initial','random'],'baseline_checkpoints':{},'openings':None,'opening_random_plies':0,'seed':2718,'bootstrap_repetitions':200,'confidence':.95},
 'metrics':{'enabled':True,'games_per_baseline':2,'threshold':.5},
 'report':{'save_games':True,'save_replay':True,'save_sac':True,'plots':True,'dpi':140,'formats':['png','svg']}
}

def merge(base,override,path=''):
 result=copy.deepcopy(base)
 for k,v in override.items():
  if k not in result:raise ValueError('Unknown configuration key: '+path+k)
  if isinstance(result[k],dict) and k not in ('board','baseline_checkpoints','optimizer_kwargs','actor_optimizer_kwargs','critic_optimizer_kwargs','scheduler_kwargs'):
   if not isinstance(v,dict):raise ValueError('Expected object: '+path+k)
   result[k]=merge(result[k],v,path+k+'.')
  else:result[k]=copy.deepcopy(v)
 return result

def configuration(game,overrides=None):
 if game not in SELFPLAY_ESP_GAMES:raise ValueError('Unknown game '+game)
 options=copy.deepcopy(overrides or {})
 if options.pop('game',game)!=game:raise ValueError('Resolved configuration belongs to another game')
 c=merge(DEFAULTS,options);c['game']=game
 c['data']['segments']=c['data']['segments'] or str(PROJECT/'Data'/game/'segments.jsonl')
 validate(c);return c

def validate(c):
 def integer(value,name,minimum=0):
  if type(value) is not int or value<minimum:raise ValueError(name+' must be integer >= '+str(minimum))
 def finite(value,name,lo=None,hi=None):
  if type(value) not in (int,float) or not math.isfinite(value) or (lo is not None and value<lo) or (hi is not None and value>hi):raise ValueError('Invalid '+name)
 integer(c['metrics']['games_per_baseline'],'metrics.games_per_baseline',2)
 if c['metrics']['games_per_baseline']%2:raise ValueError('Metric games_per_baseline must be even')
 finite(c['metrics']['threshold'],'metrics.threshold',0,1)
 integer(c['seed'],'seed');integer(c['threads'],'threads',1)
 n,s,r,e,t=c['network'],c['supervised'],c['self_play'],c['evolution'],c['test']
 integer(n['hidden_dim'],'hidden_dim',1);integer(n['hgnn_depth'],'hgnn_depth',2);integer(n['num_evolved_hyperedges'],'num_evolved_hyperedges',1)
 if n['node_pooling']!='masked':raise ValueError('Universal models require masked node pooling')
 if n['hgnn_normalization'] not in ('mean','symmetric') or n['dnn_activation'] not in ('relu','tanh','gelu'):raise ValueError('Unknown network behavior')
 if not n['policy_hidden_dims'] or any(type(v)is not int or v<1 for v in n['policy_hidden_dims']+n['value_hidden_dims']):raise ValueError('Invalid head widths')
 for key in ('max_epochs','batch_size'):integer(s[key],'supervised.'+key,1)
 if set(s['optimizer_kwargs']) & {'lr','weight_decay'}:raise ValueError('Set supervised learning_rate/weight_decay in their dedicated fields')
 if any('lr' in r[k] for k in ('actor_optimizer_kwargs','critic_optimizer_kwargs')):raise ValueError('Set actor_lr/critic_lr in their dedicated fields')
 integer(s['patience'],'patience');finite(s['min_delta'],'min_delta',0);finite(s['label_smoothing'],'label_smoothing',0,1)
 for key in ('learning_rate','gradient_clip'):finite(s[key],key,1e-15)
 for key in ('weight_decay','policy_weight','value_weight'):finite(s[key],key,0)
 if s['policy_weight']+s['value_weight']==0:raise ValueError('No supervised loss')
 if s['scheduler'] not in ('none','step','cosine','exponential'):raise ValueError('Unknown supervised scheduler')
 if s['selection_metric'] not in ('cross_entropy','loss'):raise ValueError('Unknown validation selection metric')
 for k in ('rounds_per_generation','games_per_pair','max_plies','updates_per_round','batch_size','replay_capacity','min_actor_updates'):integer(r[k],'self_play.'+k,1)
 integer(r['critic_warmup'],'critic_warmup')
 if r['games_per_pair']%2:raise ValueError('Self-play games_per_pair must be even for both seats')
 for k in ('actor_lr','critic_lr'):finite(r[k],k,1e-15)
 finite(r['gamma'],'gamma',0,1);finite(r['target_tau'],'target_tau',0,1)
 for k in ('huber_beta','prior_value_weight'):finite(r[k],k,0)
 for k in ('actor_grad_clip','critic_grad_clip'):finite(r[k],k,1e-15)
 for k in ('temperature','entropy_alpha','prior_weight'):finite(r[k],k,0)
 for k in ('generations','population_size','elite_count','tournament_size','fitness_games_per_pair','fitness_max_plies'):integer(e[k],'evolution.'+k,1)
 if e['elite_count']>e['population_size']:raise ValueError('elite_count > population_size')
 finite(e['parent_fraction'],'parent_fraction',1e-15,1);finite(e['keep_fraction'],'keep_fraction',0,1)
 for k in ('crossover_rate','parent_a_probability','mutation_rate','mutation_child_probability','hypermutation_fraction','topology_bit_flip_rate','draw_score'):finite(e[k],k,0,1)
 for k in ('blend_alpha','mutation_sigma','sigma_min','sigma_max','fitness_temperature','fitness_policy_weight','fitness_score_weight','fitness_value_weight'):finite(e[k],k,0)
 finite(e['sigma_decay'],'sigma_decay',1e-15);finite(e['burst_multiplier'],'burst_multiplier',1)
 if e['sigma_max']<e['sigma_min']:raise ValueError('sigma_max < sigma_min')
 integer(e['stagnation_patience'],'stagnation_patience',1);integer(e['min_completed_games'],'min_completed_games')
 if e['weight_clip'] is not None:finite(e['weight_clip'],'weight_clip',1e-15)
 if e['fitness_games_per_pair']%2:raise ValueError('Fitness games_per_pair must be even')
 if e['selection'] not in ('tournament','uniform','rank') or e['crossover'] not in ('uniform','arithmetic','blend') or e['mutation'] not in ('gaussian','uniform','reset'):raise ValueError('Unknown genetic operator')
 if e['truncation_policy'] not in ('reject_generation','exclude'):raise ValueError('Unknown truncation policy')
 for k in ('games_per_baseline','max_plies'):integer(t[k],'test.'+k,1)
 if t['games_per_baseline']%2:raise ValueError('Test games_per_baseline must be even')
 integer(t['bootstrap_repetitions'],'bootstrap_repetitions');finite(t['confidence'],'confidence',1e-12,1-1e-12)
 names=t['baselines']+list(t['baseline_checkpoints'])
 if len(names)!=len(set(names)):raise ValueError('Baseline names must be unique')
 integer(t['opening_random_plies'],'opening_random_plies');integer(t['seed'],'test.seed')
 for k in ('temperature','baseline_temperature'):finite(t[k],k,0)
 if any(x not in ('initial','supervised','random') for x in t['baselines']):raise ValueError('Use baseline_checkpoints for named external models')
 if c['data']['missing_policy'] not in ('error','skip_supervised','generate_teacher'):raise ValueError('Invalid missing-data policy')
 for k in ('max_rows_per_split','max_per_kind'):
  if c['data'][k] is not None:integer(c['data'][k],k,1)
 for section in (s,r,e):
  if not isinstance(section['freeze'],list) or any(not isinstance(p,str) for p in section['freeze']):raise ValueError('freeze must be a list of parameter prefixes')
 if not set(c['report']['formats'])<= {'png','svg','pdf'}:raise ValueError('Plot formats must be png/svg/pdf')
 for k in ('teacher_rollouts','teacher_positions_per_rollout','teacher_depth','teacher_max_nodes'):integer(c['data'][k],k,1)
 integer(c['data']['encoding_cache_size'],'encoding_cache_size')
 integer(c['data']['teacher_warmup_plies'],'teacher_warmup_plies')
 integer(e['diagnostic_positions'],'diagnostic_positions',1)
 if e['enabled'] and e['population_size']<2:raise ValueError('Evolution needs at least two population members')
 integer(c['report']['dpi'],'dpi',30)
 return c
