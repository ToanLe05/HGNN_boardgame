import torch
from .topology import N,XY,PHASE,ORTHOGONAL,MOVEMENT,OUTER
from .rules import endpoints,owner
FEATURE_NAMES=('empty','soldier1','soldier2','captain1','captain2','p1_to_move','x','y','phase','outer','orthogonal_degree','movement_degree','friendly_orthogonal','enemy_orthogonal','friendly_movement','enemy_movement','p1_remaining','p2_remaining','history_plies','last_source','last_target')
STATE_FEATURE_DIM=len(FEATURE_NAMES)
def board_to_tensor(board):
    x=torch.zeros((N,STATE_FEATURE_DIM));last=endpoints(board.moves[-1]) if board.moves else (-1,-1)
    for i,p in enumerate(board.points):
        x[i,p]=1;x[i,5:]=torch.tensor([board.turn,XY[i][0]/13,XY[i][1]/13,PHASE[i],i in OUTER,len(ORTHOGONAL[i])/3,len(MOVEMENT[i])/6,sum(owner(board.points[j])==board.player for j in ORTHOGONAL[i])/3,sum(owner(board.points[j])==3-board.player for j in ORTHOGONAL[i])/3,sum(owner(board.points[j])==board.player for j in MOVEMENT[i])/6,sum(owner(board.points[j])==3-board.player for j in MOVEMENT[i])/6,board.counts[0]/18,board.counts[1]/18,len(board.moves)/1000,i==last[0],i==last[1]])
    return x
