import torch
from .rules import endpoints,move_name
from .topology import NEIGHBORS
ACTION_FEATURE_NAMES=('enter_centre','leave_centre','rim_step','enemy_neighbors_source','successor_legal_moves','wins_now','successor_repetitions')
ACTION_FEATURE_DIM=len(ACTION_FEATURE_NAMES)
ACTION_SIZE=81
def move_to_action(move):
    s,t=endpoints(move);return 9*s+t
def action_to_move(index):
    if type(index) is not int or not 0<=index<81:raise ValueError('Invalid index')
    return move_name(*divmod(index,9))
def legal_candidates(board):return list(board.legal_moves)
def move_footprint(board,move):
    s,t=endpoints(move);return sorted({s,t,*NEIGHBORS[s],*NEIGHBORS[t]})
def encode_candidates(board,moves):
    moves=list(moves);features=torch.zeros((len(moves),ACTION_FEATURE_DIM));related=torch.zeros((len(moves),9))
    for i,m in enumerate(moves):
        if m not in board.legal_moves:raise ValueError('Illegal candidate')
        s,t=endpoints(m);after=board.successor(m);related[i,move_footprint(board,m)]=1
        features[i]=torch.tensor([t==0,s==0,s!=0 and t!=0,sum(board.points[n]==3-board.player for n in NEIGHBORS[s])/8,
            len(after.legal_moves)/8,after.outcome() is not None,min(after.counts[after.position_key()],10)/10])
    return dict(node_mask=torch.ones(related.shape[1], dtype=torch.bool), **dict(source=torch.tensor([endpoints(m)[0] for m in moves],dtype=torch.long),target=torch.tensor([endpoints(m)[1] for m in moves],dtype=torch.long),related=related,features=features))
