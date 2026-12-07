import torch
from .topology import MAX_NODES
FEATURE_NAMES=('empty','p1','p2','p1_to_move','x','y','edge_a','edge_b','edge_c','degree','friendly_neighbors','enemy_neighbors','swap_available','swap_rule','active_cell','triangle','kadon93','last_placement','board_size')
STATE_FEATURE_DIM=len(FEATURE_NAMES)
def board_to_tensor(board):
    x=torch.zeros((MAX_NODES,STATE_FEATURE_DIM));last=board.moves[-1] if board.moves else None
    for i,p in enumerate(board.points):
        mask=board.edge_masks[i];ns=board.neighbors[i];x[i,p]=1
        x[i,3:]=torch.tensor([board.turn,*board.xy[i],bool(mask&1),bool(mask&2),bool(mask&4),len(ns)/6,
            sum(board.points[j]==board.player for j in ns)/6,sum(board.points[j]==3-board.player for j in ns)/6,
            'swap' in board.legal_moves,board.swap,1,board.variant=='triangle',board.variant=='kadon93',board.names[i]==last,len(board.points)/MAX_NODES])
    return x
