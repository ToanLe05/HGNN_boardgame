"""Native rule/encoding adapters; universal transfer shares weights, not rules."""
from collections import OrderedDict
import importlib,json
def module(game,name):return importlib.import_module(game+'.'+name)
class Adapter:
    def __init__(self,game,board_kwargs=None,encoding_cache_size=128):
        from .config import SELFPLAY_ESP_GAMES
        if game not in SELFPLAY_ESP_GAMES:raise ValueError('Unknown game')
        self.game=game;self.board_kwargs=dict(board_kwargs or {});self.cache=OrderedDict();self.cache_size=encoding_cache_size
    def board(self):
        if self.game=='Chess':
            import chess
            return chess.Board(**self.board_kwargs)
        return module(self.game,'rules').Board(**self.board_kwargs)
    def snapshot(self,board):
        native=module('Chess','replay_rl').snapshot(board) if self.game=='Chess' else board.snapshot()
        return dict(game=self.game,native=native)
    def restore(self,observation):
        if observation.get('game',self.game)!=self.game:raise ValueError('Observation belongs to another game')
        native=observation.get('native',observation)
        if self.game=='Othello':return module('Othello','hgnn').restore(native)
        return module(self.game,'replay_rl' if self.game=='Chess' else 'rules').restore(native)
    def outcome(self,board):return board.outcome(claim_draw=False) if self.game=='Chess' else board.outcome()
    def push(self,board,move):
        if self.game=='Chess':board.push_uci(move)
        else:board.push(move)
    def legal_names(self,board):
        if self.outcome(board) is not None:return []
        return [m.uci() for m in board.legal_moves] if self.game=='Chess' else list(board.legal_moves)
    def observe_board(self,board):
        if self.game=='Othello':return module('Othello','hgnn').observe(board)
        env=module(self.game,'environment');cls=getattr(env,'ChessEnvironment' if self.game=='Chess' else self.game+'Environment')
        observation=cls(board).observe()
        if self.game=='Chess':observation=dict(observation,moves=[m if isinstance(m,str) else m.uci() for m in observation['moves']])
        return observation
    def _key(self,obs):return json.dumps(obs,sort_keys=True,separators=(',',':'))
    def remember(self,obs,encoded):
        if self.cache_size<1:return
        key=self._key(obs);self.cache[key]=encoded;self.cache.move_to_end(key)
        while len(self.cache)>self.cache_size:self.cache.popitem(last=False)
    def encode(self,obs):
        key=self._key(obs)
        if key in self.cache:self.cache.move_to_end(key);return self.cache[key]
        result=self.observe_board(self.restore(obs));self.remember(obs,result);return result
    def forward(self,agent,obs):
        from .universal import GameView
        import torch
        encoded=self.encode(obs);view=agent if isinstance(agent,GameView) else GameView(agent,self.game)
        device=next(view.parameters()).device
        return view(encoded['state'].to(device),encoded['H'].to(device),{k:v.to(device) for k,v in encoded['candidates'].items()})
    def cache_row(self,row):
        if 'observation' in row:b=self.restore(row['observation'])
        elif self.game=='Chess':b=module('Chess','supervised').restore_board(row)
        else:b=module(self.game,'rules').Board(row['fen'],row.get('moves',[]))
        obs=self.observe_board(b)
        if row['target'] not in obs['moves']:raise ValueError('Illegal data target')
        return dict(obs,row=row,target=obs['moves'].index(row['target']),value=row.get('value'))
