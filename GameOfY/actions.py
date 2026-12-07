import torch

ACTION_FEATURE_NAMES=('placement','swap','target_index','friendly_context','enemy_context','wins_now','draws_now','empty_fraction','history_plies')
ACTION_FEATURE_DIM=len(ACTION_FEATURE_NAMES)
def move_to_action(board,move):return len(board.names) if move=='swap' else board.names.index(move)
def action_to_move(board,index):
    if type(index)is not int or index<0:raise ValueError('Invalid action')
    return board.names[index] if index<len(board.names) else 'swap' if index==len(board.names) else (_ for _ in ()).throw(ValueError('Action out of range'))
def legal_candidates(board):return list(board.legal_moves)
def encode_candidates(board,moves):
    moves=list(moves);f=torch.zeros((len(moves),ACTION_FEATURE_DIM));r=torch.zeros((len(moves),190));targets=[]
    active=len(board.points)
    for k,m in enumerate(moves):
        if m not in board.legal_moves:raise ValueError('Illegal candidate')
        swap=m=='swap';i=-1 if swap else board.names.index(m);targets.append(i)
        related=set(range(active)) if swap else {i}
        if not swap and hasattr(board,'neighbors'):related.update(board.neighbors[i])
        if not swap and hasattr(board,'lines'):related.update(j for line in board.lines if i in line for j in line)
        r[k,sorted(related)]=1;after=board.successor(m);o=after.outcome()
        f[k]=torch.tensor([not swap,swap,max(i,0)/190,sum(board.points[j]==board.player for j in related)/190,sum(board.points[j]==3-board.player for j in related)/190,o is not None and o.winner==board.turn,o is not None and o.winner is None,board.points.count(0)/active,len(board.moves)/1000])
    return dict(source=torch.full((len(moves),),-1,dtype=torch.long),target=torch.tensor(targets,dtype=torch.long),related=r,features=f,node_mask=torch.arange(190)<active)
