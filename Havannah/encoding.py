import torch
FEATURE_NAMES=('empty','p1','p2','p1_to_move','q','r','corner','edge','degree','friendly_neighbors','enemy_neighbors','swap_available','active_cell','last_placement','board_size')
STATE_FEATURE_DIM=len(FEATURE_NAMES)
def board_to_tensor(board):
    x=torch.zeros((271,15));radius=board.size-1;last=board.moves[-1] if board.moves else None
    for i,p in enumerate(board.points):
        q,r=board.cells[i];ns=board.neighbors[i];x[i,p]=1
        x[i,3:]=torch.tensor([board.turn,q/radius,r/radius,bool(board.corner_masks[i]),bool(board.edge_masks[i]),len(ns)/6,sum(board.points[j]==board.player for j in ns)/6,sum(board.points[j]==3-board.player for j in ns)/6,'swap' in board.legal_moves,1,board.names[i]==last,board.size/10])
    return x
