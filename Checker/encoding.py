import torch
from .rules import owner,move_path
from .topology import PLAYABLE
FEATURE_NAMES=('empty','man1','man2','king1','king2','p1_to_move','row','column','playable','quiet_clock','repetitions','history_plies','promotion_rank1','promotion_rank2','last_source','last_target')
STATE_FEATURE_DIM=len(FEATURE_NAMES)
def board_to_tensor(board):
    x=torch.zeros((64,STATE_FEATURE_DIM));last=move_path(board.moves[-1]) if board.moves else (-1,-1)
    for i,p in enumerate(board.points):
        x[i,p]=1;x[i,5:]=torch.tensor([board.turn,i//8/7,i%8/7,i in PLAYABLE,min(board.quiet_clock,80)/80,min(board.counts[board.position_key()],3)/3,len(board.moves)/1000,i//8==7,i//8==0,i==last[0],i==last[-1]])
    return x
