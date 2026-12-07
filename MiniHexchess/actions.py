import torch
from .rules import endpoints
ACTION_FEATURE_NAMES=('capture','promote_rook','promote_bishop','promote_knight','gives_check','wins_now','draws_now','quiet_clock')
ACTION_FEATURE_DIM=len(ACTION_FEATURE_NAMES)
def move_to_action(move):endpoints(move);return move
def action_to_move(action):endpoints(action);return action
def legal_candidates(board):return list(board.legal_moves)
def encode_candidates(board,moves):
    moves=list(moves);f=torch.zeros((len(moves),8));r=torch.zeros((len(moves),37))
    for k,m in enumerate(moves):
        if m not in board.legal_moves:raise ValueError('Illegal candidate')
        a,b=endpoints(m);r[k,[a,b]]=1;after=board.successor(m);o=after.outcome()
        f[k]=torch.tensor([b in board.pieces,m.endswith('r'),m.endswith('b'),m.endswith('n'),after.is_check(),o is not None and o.winner==board.turn,o is not None and o.winner is None,after.halfmove_clock/100])
    return dict(source=torch.tensor([endpoints(m)[0] for m in moves],dtype=torch.long),target=torch.tensor([endpoints(m)[1] for m in moves],dtype=torch.long),related=r,features=f,node_mask=torch.ones(37,dtype=torch.bool))
