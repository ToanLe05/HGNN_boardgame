import torch
from .topology import XY,NEIGHBORS
from .rules import endpoints
FEATURE_NAMES=('empty','p1','p2','p1_to_move','x','y','centre','friendly_neighbors','enemy_neighbors','empty_neighbors','repetitions','history_plies','last_source','last_target')
STATE_FEATURE_DIM=len(FEATURE_NAMES)
def board_to_tensor(board):
    x=torch.zeros((9,STATE_FEATURE_DIM));last=endpoints(board.moves[-1]) if board.moves else (-1,-1)
    for i,p in enumerate(board.points):
        x[i,p]=1;x[i,3:]=torch.tensor([board.turn,*XY[i],i==0,sum(board.points[j]==board.player for j in NEIGHBORS[i])/8,sum(board.points[j]==3-board.player for j in NEIGHBORS[i])/8,sum(board.points[j]==0 for j in NEIGHBORS[i])/8,min(board.counts[board.position_key()],10)/10,len(board.moves)/1000,i==last[0],i==last[1]])
    return x
