"""Behavioral regression tests for the four shared training improvements."""
import copy
import importlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from hgnn_boardgame.configuration import network_config
from hgnn_boardgame.diagnostics import policy_diagnostics
from hgnn_boardgame.models import GeneralBoardAgent, HGNNLayer
from hgnn_boardgame.population import ModuleESP
from hgnn_boardgame.replay_rl import DiscreteSAC
from test_shared_agent import ToyAdapter, ToyConfig, observation, toy_session


GAMES = ('Chess','Xiangqi','Go','Agon','Checker','Shogi','WatermelonChess',
         'MuTorere','Hex','GameOfY','ScoreFour','Havannah','MiniHexchess')


class TrainingImprovementsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(301)

    def test_both_normalizations_match_explicit_matrix_and_gradients(self):
        H = torch.tensor([[1.,1.], [1.,0.], [1.,0.], [0.,0.]])
        x = torch.rand(4,3,requires_grad=True)
        for mode in ('mean','symmetric'):
            layer = HGNNLayer(3,2,mode)
            dv = H.sum(1).clamp(min=1)
            de = torch.diag(H.sum(0).clamp(min=1).reciprocal())
            if mode == 'symmetric':
                scale = torch.diag(dv.rsqrt())
                operator = scale @ H @ de @ H.T @ scale
            else:
                operator = torch.diag(dv.reciprocal()) @ H @ de @ H.T
            expected = torch.relu(layer.linear(operator @ x))
            self.assertTrue(torch.allclose(layer(x,H),expected,atol=1e-6))
            layer(x,H).sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_padding_is_invisible_including_global_actions_and_evolved_edges(self):
        for normalization in ('mean','symmetric'):
            agent = GeneralBoardAgent(3,8,0,num_nodes=9,num_hyperedges=2,
                hgnn_normalization=normalization,node_pooling='masked')
            agent.hgnn1.use_evolved_topology = True
            x = torch.randn(9,3)
            H = torch.eye(9)[:,:4]
            mask = torch.arange(9)<4
            candidates = dict(source=torch.tensor([-1,1]),target=torch.tensor([2,-1]),
                related=torch.ones(2,9),features=torch.zeros(2,0),node_mask=mask)
            before = agent(x,H,candidates)
            altered = x.clone(); altered[4:] = 10000.
            graph = H.clone();graph[4:] = 1.
            agent.hgnn1.incidence[4:] = 1.
            after = agent(altered,graph,candidates)
            for a,b in zip(before,after):self.assertTrue(torch.allclose(a,b,atol=1e-6))
            self.assertTrue(torch.equal(agent.encode(altered,graph,mask)[4:],torch.zeros(5,8)))
            (after[0].sum()+after[1].sum()).backward()
            self.assertTrue(torch.isfinite(agent.skip.weight.grad).all())
        # Also invariant to how many padding nodes exist, not only their content.
        small = GeneralBoardAgent(3,8,0,node_pooling='masked')
        large = copy.deepcopy(small)
        x = torch.randn(4,3); H = torch.eye(4)
        c = dict(source=torch.tensor([-1]),target=torch.tensor([1]),related=torch.ones(1,4),
                 features=torch.zeros(1,0),node_mask=torch.ones(4,dtype=torch.bool))
        extended = dict(c,related=torch.ones(1,9),node_mask=torch.arange(9)<4)
        for a,b in zip(small(x,H,c),large(torch.cat((x,torch.randn(5,3))),
                      torch.cat((H,torch.zeros(5,4))),extended)):
            self.assertTrue(torch.allclose(a,b,atol=1e-6))

    def test_invalid_masks_rejected_and_all_mode_preserves_legacy_behavior(self):
        obs=observation()
        agent=toy_session().agent
        expected=ToyAdapter.forward(agent,obs)
        obs['candidates']['node_mask']=torch.zeros(9,dtype=torch.bool)
        for a,b in zip(expected,ToyAdapter.forward(agent,obs)):self.assertTrue(torch.equal(a,b))
        agent.node_pooling='masked'
        with self.assertRaisesRegex(ValueError,'node_mask'):ToyAdapter.forward(agent,obs)

    def test_sac_budget_counters_metrics_and_resume(self):
        session=toy_session();sac=DiscreteSAC(session,ToyAdapter())
        sac.critic_warmup=2;sac.min_actor_updates=3
        row=dict(obs=observation(),action='left',reward=1.,next=None,done=True)
        sac.buffer.add_episode([row])
        before=session.agent.policy_head[-1].weight.detach().clone()
        result=sac.train_updates(1,batch_size=1)
        self.assertEqual((sac.updates,sac.actor_updates),(5,3))
        self.assertEqual(result['performed_actor_updates'],3)
        self.assertTrue(result['actor_budget_met'])
        self.assertFalse(torch.equal(before,session.agent.policy_head[-1].weight))
        for key in ('policy_entropy','normalized_entropy','kl_to_prior'):
            self.assertTrue(math.isfinite(result[key]))
        result=sac.train_updates(1,batch_size=1)
        self.assertEqual(result['performed_updates'],1)  # floor is not charged every game
        restored=DiscreteSAC(toy_session(),ToyAdapter())
        restored.restore_training_state(dict(sac_training=sac.training_state()))
        self.assertEqual(restored.training_state(),sac.training_state())
        restored.restore_training_state(dict(updates=40))
        self.assertEqual(restored.actor_updates,8)
        empty=DiscreteSAC(toy_session(),ToyAdapter())
        result=empty.train_updates(1)
        self.assertFalse(result['actor_budget_met']);self.assertEqual(empty.updates,0)

    def test_all_games_masks_and_new_and_legacy_checkpoints(self):
        for game in GAMES:
            with self.subTest(game=game):
                config=importlib.import_module(game+'.config').TrainingConfig
                session_module=importlib.import_module(game+'.session')
                checkpoints=importlib.import_module(game+'.checkpoints')
                settings=config(hidden_dim=8)
                self.assertEqual(settings.evolution_mutation_std,.01)
                session=session_module.create_session(settings)
                self.assertEqual(session.agent.network_config['hgnn_normalization'],'symmetric')
                self.assertEqual(session.agent.node_pooling,'masked')
                # Checkpoint round trips must retain forward semantics, including old artifacts.
                with TemporaryDirectory() as folder:
                    path=Path(folder)/'actor.pt'
                    checkpoints.save_checkpoint(session,path)
                    loaded=checkpoints.session_from_checkpoint(path)
                    self.assertEqual(loaded.agent.network_config,session.agent.network_config)
                    payload=torch.load(path,weights_only=True)
                    for key in ('hgnn_normalization','node_pooling'):payload['network_config'].pop(key)
                    torch.save(payload,path)
                    legacy=checkpoints.session_from_checkpoint(path)
                    self.assertEqual(legacy.agent.network_config['hgnn_normalization'],'mean')
                    self.assertEqual(legacy.agent.node_pooling,'all')
                actions=importlib.import_module(game+'.actions')
                if game=='Chess':
                    import chess
                    board=chess.Board();moves=list(board.legal_moves)
                else:
                    rules=importlib.import_module(game+'.rules')
                    board=rules.Board();moves=list(board.legal_moves)
                candidates=actions.encode_candidates(board,moves)
                self.assertEqual(candidates['node_mask'].shape[0],session.H.shape[0])
                self.assertGreater(int(candidates['node_mask'].sum()),0)

    def test_validation_probes_and_elitism_without_consuming_search_rng(self):
        config=ToyConfig();config.evolution_diagnostics=True
        search=ModuleESP(toy_session(config))
        # Same synthetic evidence protocol as the existing core evaluator test.
        class Evaluator:
            def __init__(self):self.config=config;self.protocol={'representation':'toy_v1'}
            def diagnose(self,agents,references=None):
                return policy_diagnostics(agents,[dict(observation(),target=0)],ToyAdapter.forward,references)
            def evaluate(self,agents):
                records=[dict(candidate=i,games=6,white_games=3,black_games=3,wins=3,draws=0,
                    losses=3,opponents={str(j):2 for j in range(4) if i!=j},puzzle_accuracy=.5,fitness=.5)
                    for i in range(4)]
                return records,[{} for _ in range(12)]
        evaluator=Evaluator()
        # A fixed probe avoids consuming randomness in diagnostics.
        sample=dict(observation(),target=0)
        evaluator.diagnose=lambda agents,references=None:policy_diagnostics(agents,[sample],ToyAdapter.forward,references)
        baseline=copy.deepcopy(search);baseline.config.evolution_diagnostics=False
        def prepare(agents,teams):
            with torch.no_grad():
                for agent in agents:
                    for p in agent.parameters():p.add_(.01)
            return {'trained':len(agents)}
        with TemporaryDirectory() as folder:
            payload=search.generation_step(evaluator,Path(folder)/'with.pt',prepare)
            evaluator.config=baseline.config
            baseline.generation_step(evaluator,Path(folder)/'without.pt',prepare)
        self.assertEqual(set(payload['behavior_diagnostics']),{'before_training','after_training',
            'after_inheritance','after_selection_crossover','after_mutation'})
        self.assertTrue(all(payload['parent_preserved'].values()))
        self.assertEqual(search.rng.getstate(),baseline.rng.getstate())
        self.assertTrue(torch.equal(search.torch_rng.get_state(),baseline.torch_rng.get_state()))
        for group in search.subpopulations:
            for a,b in zip(search.subpopulations[group],baseline.subpopulations[group]):
                for key in a:self.assertTrue(torch.equal(a[key],b[key]))

    def test_all_game_sac_resume_retains_counters_and_forward_semantics(self):
        for game in GAMES:
            with self.subTest(game=game), TemporaryDirectory() as folder:
                sessions=importlib.import_module(game+'.session')
                config=importlib.import_module(game+'.config').TrainingConfig
                replay=importlib.import_module(game+'.replay_rl')
                learner=replay.DiscreteSAC(sessions.create_session(config(hidden_dim=8,
                    sac_critic_warmup=2,sac_min_actor_updates=3)))
                learner.updates=7;learner.actor_updates=5
                path=Path(folder)/'sac.pt';learner.save(path)
                restored=replay.DiscreteSAC.from_checkpoint(path)
                self.assertEqual(restored.training_state(),learner.training_state())
                self.assertEqual(restored.actor.network_config,learner.actor.network_config)
                self.assertEqual(restored.reference.network_config,learner.reference.network_config)
                for name in ('actor','reference','q1','q2','t1','t2'):
                    for key,value in getattr(learner,name).state_dict().items():
                        self.assertTrue(torch.equal(value,getattr(restored,name).state_dict()[key]))
                payload=torch.load(path,weights_only=True)
                payload.pop('sac_training')
                for key in ('hgnn_normalization','node_pooling'):payload['network_config'].pop(key)
                torch.save(payload,path)
                legacy=replay.DiscreteSAC.from_checkpoint(path)
                self.assertEqual(legacy.critic_warmup,32)
                self.assertEqual(legacy.actor_updates,0)
                self.assertEqual(legacy.actor.network_config['hgnn_normalization'],'mean')
                self.assertEqual(legacy.actor.node_pooling,'all')

    def test_padded_adapter_forward_uses_the_actual_active_cells(self):
        for game in ('Hex','GameOfY','Havannah'):
            with self.subTest(game=game):
                sessions=importlib.import_module(game+'.session')
                config=importlib.import_module(game+'.config').TrainingConfig
                environment=importlib.import_module(game+'.environment')
                rules=importlib.import_module(game+'.rules')
                policy=importlib.import_module(game+'.policy')
                board=rules.Board(variant='kadon93') if game=='GameOfY' else rules.Board(size=3)
                env=getattr(environment,game+'Environment')(board)
                obs=env.observe();mask=obs['candidates']['node_mask']
                self.assertEqual(int(mask.sum()),{'Hex':9,'GameOfY':93,'Havannah':19}[game])
                agent=sessions.create_session(config(hidden_dim=8)).agent
                before=policy.forward(agent,obs)
                changed=copy.deepcopy(obs)
                changed['state'][~mask]=1000
                changed['H'][~mask]=1
                for a,b in zip(before,policy.forward(agent,changed)):
                    self.assertTrue(torch.allclose(a,b,atol=1e-6))


if __name__=='__main__':unittest.main()
