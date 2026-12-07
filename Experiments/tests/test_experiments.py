import copy,importlib,json,os,tempfile,unittest
from pathlib import Path
import torch
from Experiments.config import GAMES,DEFAULTS,configuration,merge
from Experiments.adapters import Adapter,module
from Experiments.universal import make_core,GameView,save_core,load_core,native_to_core,current_schema
from Experiments.learning import play,learner,save_learner,load_learner
from Experiments.evolution import variation,reproduce
from Experiments.runner import run_game
from Experiments.suite import run_suite
from hgnn_boardgame.population import state_hash


def small():
 return dict(network=dict(hidden_dim=8,policy_hidden_dims=[8]),data=dict(max_rows_per_split=2),supervised=dict(max_epochs=1,patience=0),
  self_play=dict(games_per_pair=2,max_plies=160,updates_per_round=1,batch_size=2,critic_warmup=0,min_actor_updates=1),
  evolution=dict(generations=1,population_size=2,elite_count=2,fitness_max_plies=200),
  test=dict(games_per_baseline=2,max_plies=120,temperature=1.,baseline_temperature=1.),report=dict(plots=False))

class ExperimentTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):torch.set_num_threads(1)
 def temp(self):return tempfile.TemporaryDirectory(dir=os.environ.get('EXPERIMENT_TEST_TMP'))
 def test_all_registered_wrappers_and_encoders_share_exact_model(self):
  cfg=configuration('Toono',small());core=make_core(cfg['network']);before=state_hash(core.state_dict())
  for game in GAMES:
   self.assertTrue(callable(importlib.import_module(game+'.run_pipeline').run))
   a=Adapter(game);o=a.encode(a.snapshot(a.board()));p,v=GameView(core,game)(o['state'],o['H'],o['candidates']);self.assertEqual(len(p),len(o['moves']));self.assertTrue(torch.isfinite(p).all());self.assertTrue(torch.isfinite(v).all())
  self.assertEqual(before,state_hash(core.state_dict()))
  for game in GAMES:
   adapter=Adapter(game);board=adapter.board();adapter.push(board,adapter.legal_names(board)[0]);obs=adapter.snapshot(board)
   direct=adapter.observe_board(board);replayed=adapter.encode(obs);self.assertEqual(direct['moves'],replayed['moves'])
   torch.testing.assert_close(direct['state'],replayed['state']);torch.testing.assert_close(direct['H'],replayed['H'])
   for key in direct['candidates']:torch.testing.assert_close(direct['candidates'][key],replayed['candidates'][key])
   adapter.remember(obs,direct);self.assertIs(adapter.encode(obs),direct)
 def test_configuration_validation_and_nested_overrides(self):
  cfg=configuration('Toono',dict(evolution=dict(parent_fraction=.4,crossover='blend'),supervised=dict(max_epochs=7)))
  self.assertEqual(cfg['supervised']['max_epochs'],7);self.assertEqual(cfg['evolution']['parent_fraction'],.4)
  for bad in [dict(typo=1),dict(evolution=dict(elite_count=9)),dict(self_play=dict(games_per_pair=3)),dict(network=dict(node_pooling='all')),dict(test=dict(temperature=float('nan'))),dict(evolution=dict(mutation_rate=2))]:
   with self.assertRaises(ValueError):configuration('Toono',bad)
 def test_native_conversion_preserves_logits(self):
  from Toono.config import TrainingConfig
  from Toono.session import create_session
  from Toono.checkpoints import save_checkpoint
  a=Adapter('Toono');o=a.encode(a.snapshot(a.board()));native=create_session(TrainingConfig(hidden_dim=8,node_pooling='all'))
  with self.temp() as folder:
   path=Path(folder)/'native.pt';save_checkpoint(native,path);core,meta=native_to_core('Toono',path)
   p,v=native.agent(o['state'],o['H'],o['candidates']);pp,vv=GameView(core,'Toono')(o['state'],o['H'],o['candidates']);torch.testing.assert_close(p,pp);torch.testing.assert_close(v,vv)
 def test_checkpoint_schema_rejects_tampering(self):
  core=make_core(configuration('Toono',small())['network'])
  with self.temp() as folder:
   path=Path(folder)/'a.pt';save_core(core,path,source='unit');restored,_=load_core(path);self.assertEqual(state_hash(restored.state_dict()),state_hash(core.state_dict()))
   p=torch.load(path,weights_only=True);p['feature_schema']['version']='invalid';torch.save(p,path)
   with self.assertRaises(ValueError):load_core(path)
 def test_crossover_mutation_bounds_reproducibility_and_parent_protection(self):
  settings=configuration('Toono',small())['evolution'];settings.update(crossover_rate=1.,mutation_rate=1.,mutation_sigma=.03,weight_clip=.15)
  a=make_core(configuration('Toono',small())['network']);b=copy.deepcopy(a)
  with torch.no_grad():
   for p in b.parameters():p.add_(.2)
  before=state_hash(a.state_dict())
  for kind in ('uniform','arithmetic','blend'):
   settings['crossover']=kind;one,audit=variation(a,b,settings,torch.Generator().manual_seed(33));two,_=variation(a,b,settings,torch.Generator().manual_seed(33))
   self.assertEqual(state_hash(one.state_dict()),state_hash(two.state_dict()));self.assertGreater(audit['mutated_elements'],0)
   self.assertTrue(all(float(p.detach().abs().max())<=.150001 for p in one.parameters()))
  self.assertEqual(before,state_hash(a.state_dict()))
  settings['freeze']=['hgnn1','skip'];child,_=variation(a,b,settings,torch.Generator().manual_seed(34))
  torch.testing.assert_close(child.hgnn1.linear.weight,a.hgnn1.linear.weight);torch.testing.assert_close(child.skip.weight,a.skip.weight)
 def test_parent_fraction_and_elitism_apply(self):
  cfg=configuration('Toono',small());elites=[dict(id=str(i),core=make_core(cfg['network']),fitness=3-i) for i in range(3)]
  settings=dict(cfg['evolution'],population_size=5,elite_count=3,parent_fraction=.34,keep_fraction=.34)
  pop,audit=reproduce(elites,settings,generation=1,seed=5);self.assertEqual(len(pop),5);self.assertEqual(audit['parent_pool'],['0','1']);self.assertEqual(audit['retained'],['0','1']);self.assertEqual(len(audit['children']),3)
 def test_truncations_never_draw_or_replay(self):
  a=Adapter('Toono');core=make_core(configuration('Toono',small())['network']);g=play(a,core,core,max_plies=1,temperature=1.,seed=2)
  self.assertTrue(g['truncated']);self.assertIsNone(g['result']);self.assertFalse(g['rows'][True]);self.assertFalse(g['rows'][False])
 def test_sac_save_restore_and_actor_budget(self):
  from Toono.fixtures import capture_fixture
  a=Adapter('Toono');settings=small();settings['self_play'].update(target_tau=0.,huber_beta=.5);cfg=configuration('Toono',settings);core=make_core(cfg['network']);b,m=capture_fixture();end=b.successor(m)
  row=dict(obs=a.snapshot(b),action=m,next=None,done=True,reward=1,terminal=a.snapshot(end),perspective='same_player_turns')
  l=learner(core,a,cfg);before=[p.clone() for p in l.t1.parameters()];l.buffer.add_episode([row]);r=l.train_updates(1,1);self.assertTrue(r['actor_budget_met']);self.assertAlmostEqual(r['q_loss'],1.5,places=5)
  for old,new in zip(before,l.t1.parameters()):torch.testing.assert_close(old,new)
  with self.temp() as folder:
   path=Path(folder)/'l.pt';replay=Path(folder)/'r.gz';save_learner(l,path);l.buffer.save(replay);restored=load_learner(path,replay_path=replay)
   self.assertEqual(restored.training_state(),l.training_state());self.assertEqual(len(restored.buffer),1)
   for x,y in zip(l.actor.parameters(),restored.actor.parameters()):torch.testing.assert_close(x,y)
 def test_full_pipeline_evaluated_elites_genealogy_and_heldout(self):
  with self.temp() as folder:
   cfg=small();cfg['output']=str(Path(folder)/'run');r=run_game('Toono',cfg)
   self.assertEqual(r['status'],'completed');self.assertEqual(len(r['variation']),1);self.assertEqual(len(r['elites']),4);self.assertTrue(r['tests']);self.assertTrue(all(x['p1_games']==x['p2_games']==1 for x in r['tests']))
   self.assertTrue(all(v is None for v in r['heldout'].values()));self.assertTrue((Path(cfg['output'])/'report.html').exists())
   self.assertTrue(any(x.get('performed_actor_updates',0)>0 for x in r['self_play']))
 def test_missing_data_teacher_is_separate_and_attributed(self):
  with self.temp() as folder:
   cfg=small();cfg['output']=str(Path(folder)/'run');cfg['data'].update(missing_policy='generate_teacher',segments=str(Path(folder)/'missing.jsonl'),teacher_positions_per_rollout=2)
   cfg['self_play']['enabled']=False;cfg['evolution']['enabled']=False;cfg['test']['enabled']=False
   r=run_game('MuTorere',cfg);self.assertEqual(r['data']['status'],'generated_teacher');self.assertEqual(r['supervised']['status'],'completed');self.assertTrue(Path(r['data']['path']).is_file());self.assertIn('not public',r['data']['provenance'])
 def test_legacy_actor_schema_expansion_preserves_outputs_and_rejects_drift(self):
  from Experiments.schema_upgrade import LEGACY_BRIDGE,LEGACY_GAMES
  cfg=configuration('Toono',small());core=make_core(cfg['network']);s=copy.deepcopy(current_schema())
  s['bridge_sha256']=LEGACY_BRIDGE;s['nodes']=s['nodes'][:303];s['actions']=s['actions'][:218]
  for name in ('native_versions','native_hashes','node_indices','action_indices'):s[name]={g:s[name][g] for g in LEGACY_GAMES}
  state=copy.deepcopy(core.state_dict())
  for name in ('hgnn1.linear.weight','skip.weight'):state[name]=state[name][:,:303].clone()
  state['policy_head.0.weight']=state['policy_head.0.weight'][:,:3*cfg['network']['hidden_dim']+218].clone()
  payload=dict(schema='board_suite_core_v1',feature_schema=s,network_config=core.network_config,evolved_topology=False,model_state_dict=state,metadata={})
  adapter=Adapter('Toono');obs=adapter.encode(adapter.snapshot(adapter.board()))
  with self.temp() as folder:
   path=Path(folder)/'legacy.pt';torch.save(payload,path);expanded,meta=load_core(path)
   expected=GameView(core,'Toono')(obs['state'],obs['H'],obs['candidates']);actual=GameView(expanded,'Toono')(obs['state'],obs['H'],obs['candidates'])
   for a,b in zip(expected,actual):torch.testing.assert_close(a,b)
   self.assertEqual(torch.count_nonzero(expanded.hgnn1.linear.weight[:,303:]).item(),0)
   self.assertTrue(meta['schema_expansion']['source_outputs_preserved'])
   q=Adapter('Qubic');qo=q.encode(q.snapshot(q.board()));p,v=GameView(expanded,'Qubic')(qo['state'],qo['H'],qo['candidates']);self.assertEqual(len(p),64);self.assertTrue(torch.isfinite(v).all())
   payload['feature_schema']['native_hashes']['Chess']='tampered';torch.save(payload,path)
   with self.assertRaises(ValueError):load_core(path)
 def test_suite_zero_shot_hash_and_actual_finetune(self):
  with self.temp() as folder:
   cfg=small();cfg['evolution']['enabled']=False;cfg['data']['missing_policy']='generate_teacher';cfg['data']['teacher_positions_per_rollout']=2
   r=run_suite(dict(output=str(Path(folder)/'suite'),train_games=['Toono'],test_games=['Toono','MuTorere'],game_overrides={'Toono':cfg,'MuTorere':cfg},fine_tune_overrides={'supervised':{'max_epochs':1},'evolution':{'enabled':False}},continue_on_error=False))
   self.assertEqual(r['status'],'completed');modes={x['mode']:x for x in r['comparisons'] if x['target']=='MuTorere'};self.assertEqual(set(modes),{'zero_shot','fine_tune','scratch'})
   self.assertTrue(modes['zero_shot']['zero_shot_weights_unchanged']);self.assertEqual(modes['zero_shot']['supervised_epochs'],0);self.assertGreater(modes['fine_tune']['supervised_epochs'],0)
   self.assertEqual(modes['zero_shot']['data']['sha256'],modes['fine_tune']['data']['sha256']);self.assertEqual(modes['fine_tune']['data']['sha256'],modes['scratch']['data']['sha256']);self.assertEqual(modes['zero_shot']['source_state_hash'],modes['zero_shot']['final_state_hash']);self.assertNotEqual(modes['fine_tune']['source_state_hash'],modes['fine_tune']['final_state_hash'])
if __name__=='__main__':unittest.main()
