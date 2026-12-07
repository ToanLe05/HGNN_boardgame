import torch
from .topology import neighbors
from .rules import move_site
FEATURE_NAMES=('empty','p1','p2','p1_to_move','row','column','p1_start','p1_end','p2_start','p2_end','friendly_neighbors','enemy_neighbors','swap_available','last_placement','active_cell','board_size')
STATE_FEATURE_DIM=len(FEATURE_NAMES)
def board_to_tensor(board):
    n=board.size;x=torch.zeros((169,STATE_FEATURE_DIM));ns=neighbors(n)
    last=move_site(board.moves[-1],n) if board.moves and board.moves[-1]!='swap' else -1
    for i,p in enumerate(board.points):
        r,c=divmod(i,n);j=r*13+c;x[j,p]=1
        x[j,3:]=torch.tensor([board.turn,r/(n-1),c/(n-1),r==0,r==n-1,c==0,c==n-1,
            sum(board.points[j]==board.player for j in ns[i])/6,sum(board.points[j]==3-board.player for j in ns[i])/6,
            'swap' in board.legal_moves,i==last,1,n/13])
    return x
