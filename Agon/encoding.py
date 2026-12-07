"""91-cell Agon features; captured flags are state, not inferred geometry."""
import torch
from .rules import endpoints
from .topology import XY,RINGS,NEIGHBORS,CENTER

FEATURE_NAMES=('empty','guard1','guard2','queen1','queen2','p1_to_move','x','y','ring',
               'throne','captured','friendly_neighbors','enemy_neighbors','release_required',
               'release_queen','inner_ring','outer_ring','repetitions','history_length','last_from','last_to')
STATE_FEATURE_DIM=len(FEATURE_NAMES)


def board_to_tensor(board):
    from .rules import owner
    x=torch.zeros((91,STATE_FEATURE_DIM))
    last=endpoints(board.moves[-1]) if board.moves else (-1,-1)
    repeats=board.counts[board.position_key()]
    queen_release=bool(board.release_sources and board.points[board.release_sources[0]]>=3)
    for node,piece in enumerate(board.points):
        x[node,piece]=1
        x[node,5:]=torch.tensor([board.turn,XY[node][0]/9,XY[node][1]/9,RINGS[node]/5,
            node==CENTER,node in board.captured,
            sum(owner(board.points[p])==board.player for p in NEIGHBORS[node])/6,
            sum(owner(board.points[p])==3-board.player for p in NEIGHBORS[node])/6,
            bool(board.release_sources),queen_release,RINGS[node]==1,RINGS[node]==5,
            min(repeats,10)/10,min(len(board.moves),1000)/1000,node==last[0],node==last[1]])
    return x
