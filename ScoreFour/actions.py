import torch
from .rules import move_column,move_name

ACTION_FEATURE_NAMES=('placement','swap','target_index','friendly_context','enemy_context','wins_now','draws_now','empty_fraction','history_plies')
ACTION_FEATURE_DIM=len(ACTION_FEATURE_NAMES)
def move_to_action(move):return move_column(move)
def action_to_move(index):
    if type(index)is not int or index<0:raise ValueError('Invalid action')
    return move_name(index)
def legal_candidates(board):return list(board.legal_moves)
def encode_candidates(board,moves):
    moves=list(moves);f=torch.zeros((len(moves),ACTION_FEATURE_DIM));r=torch.zeros((len(moves),64));targets=[]
    active=len(board.points)
    for k,m in enumerate(moves):
        if m not in board.legal_moves:raise ValueError('Illegal candidate')
        swap=m=='swap';i=-1 if swap else move_column(m)+16*board.heights[move_column(m)];targets.append(i)
        related=set(range(active)) if swap else {i}
        if not swap and hasattr(board,'neighbors'):related.update(board.neighbors[i])
        if not swap and hasattr(board,'lines'):related.update(j for line in board.lines if i in line for j in line)
        r[k,sorted(related)]=1;after=board.successor(m);o=after.outcome()
        f[k]=torch.tensor([not swap,swap,max(i,0)/64,sum(board.points[j]==board.player for j in related)/64,sum(board.points[j]==3-board.player for j in related)/64,o is not None and o.winner==board.turn,o is not None and o.winner is None,board.points.count(0)/active,len(board.moves)/1000])
    return dict(source=torch.full((len(moves),),-1,dtype=torch.long),target=torch.tensor(targets,dtype=torch.long),related=r,features=f,node_mask=torch.arange(64)<active)
