"""Endpoint actions with local context and exact native successor outcomes."""
import torch
from .rules import endpoints,move_name
from .topology import PATHS

ACTION_FEATURE_NAMES=('capture_count','source_row','source_column','target_row','target_column','wins_now','draws_now','own_remaining','enemy_remaining','path_occupancy')
ACTION_FEATURE_DIM=len(ACTION_FEATURE_NAMES)
ACTION_SIZE=289
def move_to_action(move):
    a,b=endpoints(move);return a*17+b
def action_to_move(index):
    if type(index)is not int or not 0<=index<ACTION_SIZE:raise ValueError('Action out of range')
    return move_name(*divmod(index,17))
def legal_candidates(board):return list(board.legal_moves)
def move_footprint(board,move):
    a,b=endpoints(move)
    nodes={a,b}
    nodes.update(p for path in PATHS[a,b] for p in path)
    return sorted(nodes)
def encode_candidates(board,moves):
    moves=list(moves);features=torch.zeros((len(moves),ACTION_FEATURE_DIM));related=torch.zeros((len(moves),17))
    for k,m in enumerate(moves):
        if m not in board.legal_moves:raise ValueError('Illegal candidate')
        a,b=endpoints(m);after=board.successor(m);out=after.outcome();related[k,move_footprint(board,m)]=1
        def owner(p):return 0 if not p else 1 if p in (1,3) else 2
        old=sum(owner(p)==3-board.player for p in board.points);enemy=sum(owner(p)==3-board.player for p in after.points)
        features[k]=torch.tensor([(old-enemy)/18,a/17,a/17,b/17,b/17,out is not None and out.winner==board.turn,out is not None and out.winner is None,sum(owner(p)==board.player for p in after.points)/18,enemy/18,sum(bool(board.points[i]) for i in move_footprint(board,m))/17])
    return dict(source=torch.tensor([endpoints(m)[0] for m in moves],dtype=torch.long),target=torch.tensor([endpoints(m)[1] for m in moves],dtype=torch.long),related=related,features=features,node_mask=torch.ones(17,dtype=torch.bool))
