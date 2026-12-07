import torch
from .topology import xyz,LINES_BY_SITE
from .rules import move_column
FEATURE_NAMES=('empty','p1','p2','p1_to_move','x','y','z','column_height','playable','winning_line_degree','friendly_line_neighbors','enemy_line_neighbors','occupied_fraction','last_column')
STATE_FEATURE_DIM=len(FEATURE_NAMES)
def board_to_tensor(board):
    x=torch.zeros((64,STATE_FEATURE_DIM));last=move_column(board.moves[-1]) if board.moves else -1
    for i,p in enumerate(board.points):
        a,b,z=xyz(i);c=i%16;related={j for line in LINES_BY_SITE[i] for j in line if j!=i};x[i,p]=1
        x[i,3:]=torch.tensor([board.turn,a/3,b/3,z/3,board.heights[c]/4,z==board.heights[c],len(LINES_BY_SITE[i])/7,
            sum(board.points[j]==board.player for j in related)/21,sum(board.points[j]==3-board.player for j in related)/21,
            sum(board.heights)/64,c==last])
    return x
