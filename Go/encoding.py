"""Go occupancy, string liberties, history and rule context; never teacher scores."""
import torch
FEATURE_NAMES=('empty','black','white','black_to_move','row','column','group_size','liberties','last_capture','last_self_capture','consecutive_passes','history_plies','komi','board_size','previous_move')
STATE_FEATURE_DIM=len(FEATURE_NAMES)
def board_to_tensor(board):
    n=board.size;x=torch.zeros((n*n,STATE_FEATURE_DIM))
    from .rules import parse_point
    last=parse_point(board.moves[-1],n) if board.moves and board.moves[-1]!='pass' else -1
    for i,p in enumerate(board.points):
        x[i,0 if not p else 1 if p==1 else 2]=1
        group,libs=board.group_map.get(i,((),()))
        x[i,3:]=torch.tensor([board.turn,i//n/(n-1),i%n/(n-1),len(group)/(n*n),min(len(libs),8)/8,i in board.last_capture,i in board.last_self_capture,board.consecutive_passes/2,len(board.moves)/1000,board.komi/100,n/19,i==last])
    return x
