import torch
from .rules import NAMES,endpoints
FEATURE_NAMES=('empty','WP','WN','WB','WR','WK','BP','BN','BB','BR','BK','white_to_move','row','column','quiet_clock','in_check','last_source','last_target')
STATE_FEATURE_DIM=len(FEATURE_NAMES)
def board_to_tensor(board):
    x=torch.zeros((37,18));last=endpoints(board.moves[-1]) if board.moves else (-1,-1)
    for i,name in enumerate(NAMES):
        p=board.pieces.get(i);x[i,0 if p is None else 1+'PNBRK'.index(p.upper())+(0 if p.isupper() else 5)]=1
        x[i,11:]=torch.tensor([board.turn,(int(name[1])-1)/6,(ord(name[0])-97)/6,min(board.halfmove_clock,100)/100,board.is_check(),i==last[0],i==last[1]])
    return x
