import torch
from .rules import endpoints
from .topology import N,XY,ADJACENT,JUMPS
FEATURE_NAMES=('empty','p1','p2','p1_to_move','x','y','center','inner_ring','outer_ring','degree','jump_degree','p1_adjacent','p2_adjacent','p1_jump','p2_jump','p1_count','p2_count','last_source','last_target')
STATE_FEATURE_DIM=len(FEATURE_NAMES)
def board_to_tensor(board):
    x=torch.zeros((N,STATE_FEATURE_DIM));last=endpoints(board.moves[-1]) if board.moves else (-1,-1)
    for i,p in enumerate(board.points):
        x[i,p]=1;x[i,3:]=torch.tensor([board.turn,XY[i][0]/3,XY[i][1]/3,i==0,1<=i<=8,i>=9,len(ADJACENT[i])/4,len(JUMPS[i])/8,
            sum(board.points[j]==1 for j in ADJACENT[i])/4,sum(board.points[j]==2 for j in ADJACENT[i])/4,
            sum(board.points[j]==1 for j in JUMPS[i])/8,sum(board.points[j]==2 for j in JUMPS[i])/8,
            board.counts[0]/6,board.counts[1]/6,i==last[0],i==last[1]])
    return x
