import torch
from .topology import XY,NEIGHBORS
from .rules import endpoints
FEATURE_NAMES=('empty','p1','p2','p1_to_move','x','y','degree','friendly_neighbors','enemy_neighbors','last_source','last_target','history_plies')
STATE_FEATURE_DIM=len(FEATURE_NAMES)
def board_to_tensor(board):
    x=torch.zeros((21,STATE_FEATURE_DIM));last=endpoints(board.moves[-1]) if board.moves else (-1,-1)
    for i,p in enumerate(board.points):
        x[i,p]=1;x[i,3:]=torch.tensor([board.turn,*XY[i],len(NEIGHBORS[i])/4,sum(board.points[j]==board.player for j in NEIGHBORS[i])/4,sum(board.points[j]==3-board.player for j in NEIGHBORS[i])/4,i==last[0],i==last[1],len(board.moves)/1000])
    return x
