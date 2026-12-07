import torch
from .rules import BOARD_TYPES,HAND_TYPES,parse_move
from .topology import hand_node
FEATURE_NAMES=tuple(s+'_'+p for s in ('sente','gote') for p in BOARD_TYPES)+('empty','board_node','hand_node','sente_to_move','row','column','hand_count','in_check','promotion_zone','repetitions','history_plies','declare_win','declare_draw','extended_checker','hand_owner')
STATE_FEATURE_DIM=len(FEATURE_NAMES)
def board_to_tensor(board):
    x=torch.zeros((95,43));counts=board.repetition_counts();repeats=counts[board.position_key()]
    for node in range(95):
        if node<81:
            piece=board.pieces.get(node);count=0
            if piece:x[node,BOARD_TYPES.index(piece.upper())+(0 if piece[-1].isupper() else 14)]=1
        else:
            side=(node-81)//7;kind=(node-81)%7;count=board.hands[side][kind];piece=HAND_TYPES[kind] if side==0 else HAND_TYPES[kind].lower()
            x[node,BOARD_TYPES.index(piece.upper())+side*14]=1
        x[node,28:]=torch.tensor([node<81 and piece is None,node<81,node>=81,board.turn,node//9/8 if node<81 else 0,node%9/8 if node<81 else 0,count/18,board.is_check(),node<81 and (node//9>=6 if board.turn else node//9<=2),min(repeats,4)/4,len(board.moves)/1000,board.declaration_status['win'],board.declaration_status['draw'],board._extended_checker is not None,0 if node<81 else 1 if node<88 else -1])
    return x
