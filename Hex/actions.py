import torch
from .rules import move_site,move_name
from .topology import neighbors
ACTION_FEATURE_NAMES=('placement','swap','row','column','friendly_neighbors','enemy_neighbors','own_goal_edge','opponent_goal_edge')
ACTION_FEATURE_DIM=len(ACTION_FEATURE_NAMES)
ACTION_SIZE=170
def move_to_action(move):return 169 if move=='swap' else move_site(move)
def action_to_move(index):
    if type(index) is not int or not 0<=index<ACTION_SIZE:raise ValueError('Invalid action index')
    return 'swap' if index==169 else move_name(index)
def legal_candidates(board):return list(board.legal_moves)
def encode_candidates(board,moves):
    moves=list(moves);n=board.size;ns=neighbors(n);features=torch.zeros((len(moves),ACTION_FEATURE_DIM));related=torch.zeros((len(moves),169));targets=[]
    for k,m in enumerate(moves):
        if m not in board.legal_moves:raise ValueError('Illegal candidate')
        if m=='swap':
            targets.append(-1);related[k,[r*13+c for r in range(n) for c in range(n)]]=1;features[k,1]=1;continue
        i=move_site(m,n);r,c=divmod(i,n);targets.append(r*13+c);related[k,[j//n*13+j%n for j in [i,*ns[i]]]]=1
        features[k]=torch.tensor([1,0,r/(n-1),c/(n-1),sum(board.points[j]==board.player for j in ns[i])/6,
            sum(board.points[j]==3-board.player for j in ns[i])/6,(r in (0,n-1) if board.turn else c in (0,n-1)),
            (c in (0,n-1) if board.turn else r in (0,n-1))])
    return dict(node_mask=torch.tensor([i//13 < n and i%13 < n for i in range(169)], dtype=torch.bool), **dict(source=torch.full((len(moves),),-1,dtype=torch.long),target=torch.tensor(targets,dtype=torch.long),related=related,features=features))
