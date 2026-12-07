"""Versioned feature bridge with strict native-rule fingerprints and actor conversion."""
from pathlib import Path
from functools import lru_cache
import copy,hashlib,json
import torch
from torch import nn
from hgnn_boardgame.models import GeneralBoardAgent
from hgnn_boardgame.storage import atomic_torch_save
from .config import GAMES
from .adapters import module
@lru_cache(None)
def current_schema(include_othello=False):
    nodes=[];actions=[];ni={};ai={};versions={};hashes={}
    for game in (*GAMES, 'Othello') if include_othello else GAMES:
        if game=='Qubic':
            while len(nodes)<303:nodes.append('reserved_legacy_node_'+str(len(nodes)))
            while len(actions)<218:actions.append('reserved_legacy_action_'+str(len(actions)))
        if game == 'Othello':
            encoder = module(game, 'hgnn')
            nf = list(encoder.FEATURE_NAMES)
            af = list(encoder.ACTION_FEATURE_NAMES)
        else:
            nf=list(module(game,'encoding').FEATURE_NAMES);af=list(module(game,'actions').ACTION_FEATURE_NAMES)
        ni[game]=list(range(len(nodes),len(nodes)+len(nf)));ai[game]=list(range(len(actions),len(actions)+len(af)))
        nodes.extend(game+'.'+name for name in nf);actions.extend(game+'.'+name for name in af)
        rules=module(game,'rules');versions[game]=rules.REPRESENTATION_VERSION
        digest=hashlib.sha256()
        for name in ('rules','topology','encoding','actions','hypergraphs'):
            path=Path(rules.__file__).with_name(name+'.py')
            if path.exists():digest.update(name.encode());digest.update(path.read_bytes())
        if game == 'Othello':
            digest.update(b'hgnn')
            digest.update(Path(encoder.__file__).read_bytes())
        hashes[game]=digest.hexdigest()
    bridge=hashlib.sha256(json.dumps([nodes,actions,ni,ai,versions,hashes],sort_keys=True).encode()).hexdigest()
    return dict(version='board-suite-recovered-feature-schema-v1',nodes=nodes,actions=actions,
        node_indices=ni,action_indices=ai,native_versions=versions,native_hashes=hashes,bridge_sha256=bridge)
def make_core(network,device='cpu',*,game=None):
    schema=current_schema(game=='Othello');network=dict(network);enabled=network.pop('evolved_topology',False)
    config=dict(hidden_dim=64,hgnn_depth=2,num_evolved_hyperedges=8,policy_hidden_dims=[64],value_hidden_dims=[],dnn_activation='relu',hgnn_normalization='symmetric',node_pooling='masked');config.update(network)
    edges=config.pop('num_evolved_hyperedges')
    agent=GeneralBoardAgent(len(schema['nodes']),config.pop('hidden_dim'),len(schema['actions']),num_nodes=361,num_hyperedges=edges,**config).to(device)
    agent.hgnn1.use_evolved_topology=enabled;return agent
class GameView(nn.Module):
    def __init__(self,core,game):
        super().__init__();self.core=core;self.game=game
        if hasattr(core, 'native_forward'):
            if core.game != game:
                raise ValueError(f'Actor belongs to {core.game}, expected {game}')
            return
        schema=current_schema(game=='Othello')
        if game=='Othello' and core.skip.in_features!=len(schema['nodes']):
            raise ValueError('Othello requires an Othello-compatible HGNN checkpoint')
        self.node_indices=schema['node_indices'][game];self.action_indices=schema['action_indices'][game]
    @property
    def network_config(self):return self.core.network_config
    @property
    def hgnn1(self):return self.core.hgnn1
    @property
    def policy_head(self):return self.core.policy_head
    @property
    def value_head(self):return self.core.value_head
    def reset_sac_critic(self):
        if hasattr(self.core, 'reset_sac_critic'):
            return self.core.reset_sac_critic()
        from hgnn_boardgame.replay_rl import reset_linear_critic
        return reset_linear_critic(self.policy_head)

    def forward(self,x,H,candidates):
        if hasattr(self.core, 'native_forward'):
            return self.core.native_forward(x,H,candidates)
        if x.shape[1]!=len(self.node_indices) or candidates['features'].shape[1]!=len(self.action_indices):raise ValueError('Native feature width changed')
        device = self.core.skip.weight.device
        x, H = x.to(device), H.to(device)
        candidates = {name: value.to(device) for name, value in candidates.items()}
        state=x.new_zeros((x.shape[0],self.core.skip.in_features));state[:,self.node_indices]=x
        features=x.new_zeros((len(candidates['source']),self.core.policy_head[0].in_features-3*self.core.skip.out_features));features[:,self.action_indices]=candidates['features']
        return self.core(state,H,dict(candidates,features=features))
def save_core(core,path,**metadata):
    atomic_torch_save(dict(schema='board_suite_core_v1',feature_schema=copy.deepcopy(current_schema(metadata.get('game')=='Othello')),
        network_config=core.network_config,evolved_topology=core.hgnn1.use_evolved_topology,
        model_state_dict=core.state_dict(),metadata=metadata),path)
def load_core(path,device='cpu'):
    payload=torch.load(path,weights_only=True,map_location='cpu')
    if payload.get('schema')!='board_suite_core_v1':raise ValueError('Not a universal actor checkpoint')
    metadata=dict(payload.get('metadata',{}));expected=current_schema(metadata.get('game')=='Othello');actual=payload['feature_schema'];state=payload['model_state_dict']
    if actual!=expected:
        from .schema_upgrade import LEGACY_GAMES,LEGACY_BRIDGE
        valid=actual.get('bridge_sha256')==LEGACY_BRIDGE and actual.get('version')==expected['version']
        valid=valid and actual.get('nodes')==expected['nodes'][:len(actual.get('nodes',[]))] and actual.get('actions')==expected['actions'][:len(actual.get('actions',[]))]
        for field in ('native_versions','native_hashes','node_indices','action_indices'):
            valid=valid and actual.get(field)=={g:expected[field][g] for g in LEGACY_GAMES}
        if not valid:raise ValueError('Feature schema/rules/source drift; explicit compatible conversion required')
        expanded=make_core(payload['network_config']).state_dict();width=payload['network_config']['hidden_dim']
        for name,value in state.items():
            if name in ('hgnn1.linear.weight','skip.weight','policy_head.0.weight'):
                new=torch.zeros_like(expanded[name]);new[:,:value.shape[1]]=value;state[name]=new
        metadata['schema_expansion']=dict(source_outputs_preserved=True,optimizer_restored=False)
    core=make_core(dict(payload['network_config'],evolved_topology=payload.get('evolved_topology',False)),device,game=metadata.get('game'))
    core.load_state_dict(state);core.eval();return core,metadata
def native_to_core(game,path,device='cpu'):
    session=module(game,'checkpoints').session_from_checkpoint(path,device=device);native=session.agent
    core=make_core(native.network_config,device);schema=current_schema();ni=schema['node_indices'][game];ai=schema['action_indices'][game]
    source=native.state_dict();state=core.state_dict();hidden=native.network_config['hidden_dim']
    for name,value in source.items():
        if name in ('hgnn1.linear.weight','skip.weight'):
            state[name].zero_();state[name][:,ni]=value
        elif name=='policy_head.0.weight':
            state[name].zero_();state[name][:,:3*hidden]=value[:,:3*hidden];state[name][:,[3*hidden+i for i in ai]]=value[:,3*hidden:]
        elif name=='hgnn1.incidence':state[name].zero_();state[name][:value.shape[0]]=value
        else:state[name]=value
    core.load_state_dict(state);core.hgnn1.use_evolved_topology=native.hgnn1.use_evolved_topology
    return core,dict(source_game=game,source_checkpoint=str(Path(path).resolve()),source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),mapping='zero-filled explicit native feature blocks')
