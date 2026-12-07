"""Configurable supervised fitting, frozen-opponent collection and shared SAC."""
import copy,math,time,random
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from hgnn_boardgame.replay_rl import DiscreteSAC,ReplayBuffer
from hgnn_boardgame.storage import atomic_torch_save
from hgnn_boardgame.replay_choice import pick_replay_action
from hgnn_boardgame.replay_timing import summarize_move_decisions
from .universal import GameView,current_schema


def frozen_patterns(model,patterns):
 # Prefixes refer to the underlying core, e.g. hgnn1, skip, policy_head.
 names=[name.removeprefix('core.') for name,_ in model.named_parameters()]
 if any(not isinstance(prefix,str) or not any(name.startswith(prefix) for name in names) for prefix in patterns):raise ValueError('Unknown freeze prefix')
 for name,p in model.named_parameters():p.requires_grad_(not any(name.removeprefix('core.').startswith(prefix) for prefix in patterns))

@torch.no_grad()
def evaluate(core,adapter,samples,settings):
 if not samples:return None
 view=GameView(core,adapter.game);view.eval();ce=correct=mse=mae=labelled=loss=0.
 for sample in samples:
  logits,value=view(sample['state'],sample['H'],sample['candidates']);target=torch.tensor([sample['target']],device=logits.device)
  c=F.cross_entropy(logits[None],target);ce+=float(c);correct+=int(logits.argmax())==sample['target'];v=sample['value']
  m=0.
  if v is not None:m=float((value.squeeze()-v).square());mse+=m;mae+=abs(float(value.squeeze())-v);labelled+=1
  loss+=settings['policy_weight']*float(c)+settings['value_weight']*m
 return dict(positions=len(samples),accuracy=correct/len(samples),cross_entropy=ce/len(samples),value_mse=mse/labelled if labelled else None,value_mae=mae/labelled if labelled else None,value_labels=labelled,loss=loss/len(samples))

def supervised(core,adapter,samples,cfg,emit):
 optcfg=cfg['supervised'];train=[r for r in samples if r['row']['split']=='train'];val=[r for r in samples if r['row']['split']=='validation']
 if not optcfg['enabled']:return dict(status='disabled')
 if not train or not val:
  if cfg['data']['missing_policy']=='error':raise ValueError('Supervised needs independent train and validation data')
  return dict(status='unavailable',reason='No independent labelled train/validation; no synthetic data substituted')
 view=GameView(core,adapter.game);frozen_patterns(view,optcfg['freeze']);parameters=[p for p in view.parameters() if p.requires_grad]
 if not parameters:raise ValueError('All supervised parameters frozen')
 optimizer=torch.optim.Adam(parameters,lr=optcfg['learning_rate'],weight_decay=optcfg['weight_decay'],**optcfg['optimizer_kwargs'])
 scheduler=None
 if optcfg['scheduler']=='step':scheduler=torch.optim.lr_scheduler.StepLR(optimizer,**optcfg['scheduler_kwargs'])
 elif optcfg['scheduler']=='exponential':scheduler=torch.optim.lr_scheduler.ExponentialLR(optimizer,**optcfg['scheduler_kwargs'])
 elif optcfg['scheduler']=='cosine':scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,**dict({'T_max':optcfg['max_epochs']},**optcfg['scheduler_kwargs']))
 rng=random.Random(cfg['seed']);best=math.inf;best_state=None;best_epoch=None;stale=0;history=[];started=time.perf_counter();updates=0
 for epoch in range(optcfg['max_epochs']):
  view.train();rng.shuffle(train)
  for start in range(0,len(train),optcfg['batch_size']):
   batch=train[start:start+optcfg['batch_size']];optimizer.zero_grad()
   for sample in batch:
    logits,value=view(sample['state'],sample['H'],sample['candidates'])
    target=torch.tensor([sample['target']],device=logits.device)
    loss=optcfg['policy_weight']*F.cross_entropy(logits[None],target,label_smoothing=optcfg['label_smoothing'])
    if sample['value'] is not None:loss=loss+optcfg['value_weight']*(value.squeeze()-sample['value']).square()
    (loss/len(batch)).backward()
   torch.nn.utils.clip_grad_norm_(parameters,optcfg['gradient_clip']);optimizer.step();updates+=1
  v=evaluate(core,adapter,val,optcfg);record=dict(epoch=epoch+1,updates=updates,learning_rate=optimizer.param_groups[0]['lr'],seconds=time.perf_counter()-started,**v);history.append(record);emit('supervised_epoch',record)
  metric=v[optcfg['selection_metric']]
  if metric<best-optcfg['min_delta']:best=metric;best_state=copy.deepcopy(core.state_dict());best_epoch=epoch+1;stale=0
  else:stale+=1
  if scheduler:scheduler.step()
  if optcfg['patience'] and stale>=optcfg['patience']:break
 core.load_state_dict(best_state);frozen_patterns(core,[])
 return dict(status='completed',history=history,best_validation=best,selected_by='validation.'+optcfg['selection_metric'],epochs=len(history),best_epoch=best_epoch,updates=updates,training_seconds=time.perf_counter()-started)


def play(adapter, p1, p2, *, max_plies, temperature, seed, board=None, baseline_temperature=None):
    started = time.perf_counter()
    board = adapter.board() if board is None else adapter.restore(copy.deepcopy(board))
    initial = adapter.snapshot(board)
    game_start_ply = len(initial['native']['moves'])
    if adapter.outcome(board) is not None:
        raise ValueError('Match starting position is already terminal')
    views = {side: GameView(core, adapter.game) if core is not None else None
             for side, core in ((True, p1), (False, p2))}
    trajectories = {True: [], False: []}
    moves, decision_times = [], []
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    opponent_temperature = temperature if baseline_temperature is None else baseline_temperature
    for _ in range(max_plies):
        if adapter.outcome(board) is not None:
            break
        side = bool(board.turn)
        obs = adapter.snapshot(board)
        view = views[side]
        temp = temperature if side else opponent_temperature
        decision_started = time.perf_counter()
        if view is None:
            names = adapter.legal_names(board)
        else:
            encoded = adapter.observe_board(board)
            names = encoded['moves']
        if not names:
            raise RuntimeError('Nonterminal state has no legal action')
        if view is None:
            move, probability = rng.choice(names), 1 / len(names)
        else:
            view.eval()
            with torch.no_grad():
                logits, _ = view(encoded['state'], encoded['H'], encoded['candidates'])
            move, probability = pick_replay_action(logits, names, temp, generator)
        decision_seconds = time.perf_counter() - decision_started
        if view is not None:
            adapter.remember(obs, encoded)
        step = dict(obs=obs, action=move, game_start_ply=game_start_ply, decision_seconds=decision_seconds)
        if adapter.game != 'Chess':
            step.update(behavior_probability=probability, behavior_seed=seed,
                        behavior_temperature=None if view is None else temp)
        trajectories[side].append(step)
        adapter.push(board, move)
        moves.append(move)
        decision_times.append(decision_seconds)
    outcome = adapter.outcome(board)
    rows = {True: [], False: []}
    final = adapter.snapshot(board)
    timing = summarize_move_decisions(decision_times)
    if outcome is not None:
        for side, steps in trajectories.items():
            reward = 0 if outcome.winner is None else 1 if outcome.winner == side else -1
            for i, step in enumerate(steps):
                done = i == len(steps) - 1
                rows[side].append(dict(**step, next=None if done else steps[i+1]['obs'], done=done,
                                       reward=reward if done else 0, terminal=final if done else None,
                                       perspective='same_player_turns', game_timing=timing if done else None))
    return dict(seed=seed, temperature_p1=temperature, temperature_p2=opponent_temperature,
                finished=outcome is not None, truncated=outcome is None,
                winner=None if outcome is None else outcome.winner, result=None if outcome is None else outcome.result(),
                environment_steps=len(moves), elapsed_seconds=time.perf_counter()-started,
                rows=rows, moves=moves, initial=initial, final=final, **timing)

class SACAdapter:
 def __init__(self,adapter,capacity):self.native=adapter;self.capacity=capacity
 def action_names(self,obs):return self.native.encode(obs)['moves']
 def forward(self,agent,obs):return self.native.forward(agent,obs)
 def distribution(self,agent,obs,config,training=False):
  logits,value=self.forward(agent,obs);logp=logits.log_softmax(0);return logp.exp(),logp,value,torch.ones_like(logits,dtype=torch.bool)
 def accepts_transition(self,row):return row.get('perspective')=='same_player_turns'
 def create_buffer(self,seed):
  details=(dict(game=self.native.game,restore=self.native.restore)
           if getattr(self.native, 'replay_details', self.native.game not in ('Chess','Othello'))
           else {})
  return ReplayBuffer(self.action_names,capacity=self.capacity,seed=seed,**details)


def learner(core,adapter,cfg):
 r=cfg['self_play'];view=GameView(core,adapter.game);frozen_patterns(view,r['freeze'])
 settings=SimpleNamespace(sac_critic_warmup=r['critic_warmup'],sac_min_actor_updates=r['min_actor_updates'],
   sac_target_tau=r['target_tau'],sac_huber_beta=r['huber_beta'],sac_prior_value_weight=r['prior_value_weight'],sac_actor_grad_clip=r['actor_grad_clip'],sac_critic_grad_clip=r['critic_grad_clip'])
 session=SimpleNamespace(agent=view,config=settings,optimizer=None,completed_games=0,policy_version=0)
 if not any(p.requires_grad for p in view.parameters()):raise ValueError('All SAC actor parameters frozen')
 l=DiscreteSAC(session,SACAdapter(adapter,r['replay_capacity']),seed=cfg['seed'],gamma=r['gamma'],alpha=r['entropy_alpha'],prior_weight=r['prior_weight'])
 l.experiment_self_play=copy.deepcopy(r);l.experiment_seed=cfg['seed']
 l.actor_optimizer=torch.optim.Adam(l.actor.parameters(),lr=r['actor_lr'],**r['actor_optimizer_kwargs'])
 l.q_optimizer=torch.optim.Adam(list(l.q1.parameters())+list(l.q2.parameters()),lr=r['critic_lr'],**r['critic_optimizer_kwargs'])
 l.session.optimizer=l.actor_optimizer
 # Cloned critics must learn even if parts of the actor are frozen for fine-tune.
 for q in (l.q1,l.q2):q.requires_grad_(True)
 return l


def save_learner(l,path):
 payload={n:getattr(l,n).state_dict() for n in ('actor','reference','q1','q2','t1','t2','actor_optimizer','q_optimizer')}
 payload.update(schema='board_suite_sac_v1',feature_schema=current_schema(l.adapter.native.game=='Othello'),game=l.adapter.native.game,board_kwargs=l.adapter.native.board_kwargs,network_config=l.actor.network_config,
                evolved_topology=l.actor.hgnn1.use_evolved_topology,training=l.training_state(),gamma=l.gamma,alpha=l.alpha,prior_weight=l.prior_weight,
                replay_rng=l.buffer.rng.getstate(),torch_rng=torch.get_rng_state(),self_play_config=l.experiment_self_play,seed=l.experiment_seed,
                completed_games=l.session.completed_games,policy_version=l.session.policy_version)
 atomic_torch_save(payload,path)


def load_learner(path,device='cpu',replay_path=None):
 """Restore SAC state exactly; this does not resume the entire GA/suite schedule."""
 from .universal import make_core
 from .adapters import Adapter
 from .config import configuration
 p=torch.load(path,weights_only=True,map_location='cpu')
 if p.get('schema')!='board_suite_sac_v1' or p['feature_schema']!=current_schema(p['game']=='Othello'):raise ValueError('Incompatible SAC feature/rule schema')
 cfg=configuration(p['game'],dict(network=dict(p['network_config'],evolved_topology=p['evolved_topology']),self_play=p['self_play_config'],seed=p['seed']))
 core=make_core(cfg['network'],device,game=p['game']);l=learner(core,Adapter(p['game'],p.get('board_kwargs',{})),cfg)
 for name in ('actor','reference','q1','q2','t1','t2','actor_optimizer','q_optimizer'):getattr(l,name).load_state_dict(p[name])
 l.restore_training_state({'sac_training':p['training']});l.session.completed_games=p['completed_games'];l.session.policy_version=p['policy_version']
 l.buffer.rng.setstate(p['replay_rng']);torch.set_rng_state(p['torch_rng'])
 if replay_path is not None:
  l.buffer.load(replay_path)
  if any(row.get('obs',{}).get('game')!=p['game'] or row.get('perspective')!='same_player_turns' for row in l.buffer.rows):raise ValueError('Replay belongs to a different game/perspective')
 return l
