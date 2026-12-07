"""Small game-independent fixtures and regression tests for the shared Agent."""
from dataclasses import dataclass
import unittest
import torch
from hgnn_boardgame.session import create_session
from hgnn_boardgame.replay_rl import ReplayBuffer
@dataclass
class ToyConfig:
    hidden_dim:int=8
    hgnn_depth:int=2
    num_evolved_hyperedges:int=2
    policy_hidden_dims:tuple=(8,)
    value_hidden_dims:tuple=()
    dnn_activation:str='relu'
    hgnn_normalization:str='mean'
    node_pooling:str='all'
    learning_rate:float=.002
    evolution_top_k:int=2
    fitness_alpha:float=.5
    fitness_self_play_games:int=6
    subpopulation_size:int=2
    collaboration_trials:int=2
    evolution_mutation_rate:float=.1
    evolution_mutation_std:float=.01
    evolution_burst_patience:int=5
    evolution_diagnostics:bool=False
    def network_config(self):
        return dict(hidden_dim=self.hidden_dim,hgnn_depth=self.hgnn_depth,
            num_evolved_hyperedges=self.num_evolved_hyperedges,policy_hidden_dims=list(self.policy_hidden_dims),
            value_hidden_dims=list(self.value_hidden_dims),dnn_activation=self.dnn_activation,
            hgnn_normalization=self.hgnn_normalization,node_pooling=self.node_pooling)
def observation():
    return dict(state=torch.arange(27,dtype=torch.float32).reshape(9,3)/27,H=torch.eye(9),
        candidates=dict(source=torch.tensor([0,1]),target=torch.tensor([1,2]),
            related=torch.eye(9)[:2],features=torch.zeros(2,0),node_mask=torch.ones(9,dtype=torch.bool)))
def toy_session(config=None):
    return create_session(config or ToyConfig(),node_features_dim=3,action_features_dim=0,num_nodes=9,H=torch.eye(9))
class ToyAdapter:
    action_names=staticmethod(lambda obs:['left','right'])
    create_buffer=staticmethod(lambda seed:ReplayBuffer(ToyAdapter.action_names,seed=seed))
    accepts_transition=staticmethod(lambda row:True)
    @staticmethod
    def forward(agent,obs):return agent(obs['state'],obs['H'],obs['candidates'])
    @staticmethod
    def distribution(agent,obs,config,training=False):
        logits,value=ToyAdapter.forward(agent,obs);logp=logits.log_softmax(0)
        return logp.exp(),logp,value,torch.ones_like(logits,dtype=torch.bool)
class SharedAgentTests(unittest.TestCase):
    def test_shapes_and_gradient(self):
        s=toy_session();p,v=ToyAdapter.forward(s.agent,observation())
        self.assertEqual(p.shape,(2,));self.assertEqual(v.shape,(1,))
        (-p.log_softmax(0)[0]+v.square().sum()).backward()
        self.assertTrue(torch.isfinite(s.agent.skip.weight.grad).all())
    def test_sessions_do_not_share_parameters(self):
        a,b=toy_session(),toy_session()
        self.assertNotEqual(a.agent.skip.weight.data_ptr(),b.agent.skip.weight.data_ptr())
if __name__=='__main__':unittest.main()
