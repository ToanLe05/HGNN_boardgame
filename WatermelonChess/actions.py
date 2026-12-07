import torch
from .rules import parse_move,move_name,endpoints
from .topology import NEIGHBORS
ACTION_FEATURE_NAMES=('capture','source_degree','target_degree','victim_degree','friendly_at_target','enemy_at_target','empty_at_target','wins_now','successor_repetitions')+tuple(f'capture_site_{i}' for i in range(21))
ACTION_FEATURE_DIM=len(ACTION_FEATURE_NAMES)
ACTION_SIZE=21*21*22
def move_to_action(move):
    s,t,c=parse_move(move);return (s*21+t)*22+c+1
def action_to_move(index):
    if type(index) is not int or not 0<=index<ACTION_SIZE:raise ValueError('Invalid index')
    pair,c=divmod(index,22);return move_name(*divmod(pair,21),c-1)
def legal_candidates(board):return list(board.legal_moves)
def move_footprint(board,move):
    s,t,c=parse_move(move);return sorted({s,t,*NEIGHBORS[s],*NEIGHBORS[t]}|({c,*NEIGHBORS[c]} if c>=0 else set()))
def encode_candidates(board,moves):
    moves=list(moves);features=torch.zeros((len(moves),ACTION_FEATURE_DIM));related=torch.zeros((len(moves),21))
    for i,m in enumerate(moves):
        if m not in board.legal_moves:raise ValueError('Illegal candidate')
        s,t,c=parse_move(m);after=board.successor(m);outcome=after.outcome();related[i,move_footprint(board,m)]=1
        features[i,:9]=torch.tensor([c>=0,len(NEIGHBORS[s])/4,len(NEIGHBORS[t])/4,len(NEIGHBORS[c])/4 if c>=0 else 0,
            sum(after.points[n]==board.player for n in NEIGHBORS[t])/4,sum(after.points[n]==3-board.player for n in NEIGHBORS[t])/4,
            sum(after.points[n]==0 for n in NEIGHBORS[t])/4,outcome is not None and outcome.winner==board.turn,
            min(after.counts[after.position_key()],10)/10])
        if c>=0:features[i,9+c]=1
    return dict(node_mask=torch.ones(related.shape[1], dtype=torch.bool), **dict(source=torch.tensor([endpoints(m)[0] for m in moves],dtype=torch.long),target=torch.tensor([endpoints(m)[1] for m in moves],dtype=torch.long),related=related,features=features))
