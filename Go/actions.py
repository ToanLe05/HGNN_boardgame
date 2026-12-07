"""Placement candidates and a global pass action, using the shared scorer."""
import torch
from .rules import PASS,parse_point,point_name,string_at

ACTION_FEATURE_NAMES=('pass','captured','self_captured','successor_liberties',
                      'successor_string_size','joins_strings','ends_game')
ACTION_FEATURE_DIM=len(ACTION_FEATURE_NAMES)


def move_to_action(move,size=19):
    return size*size if move==PASS else parse_point(move,size)


def action_to_move(index,size=19):
    if type(index) is not int or not 0 <= index <= size*size: raise ValueError('Action out of range')
    return PASS if index==size*size else point_name(index,size)


def legal_candidates(board): return board.legal_moves


def move_footprint(board,move):
    if move==PASS: return list(range(board.size**2))
    point=parse_point(move,board.size)
    related={point,*board.neighbors[point]}
    for other in board.neighbors[point]:
        if other in board.group_map:
            stones,liberties=board.group_map[other]
            related.update(stones|liberties)
    _,captured,self_captured=board.legal_plays[move]
    related.update(captured); related.update(self_captured)
    return sorted(related)


def encode_candidates(board,moves):
    moves=list(moves); legal=set(board.legal_moves); n=board.size**2
    features=torch.zeros((len(moves),ACTION_FEATURE_DIM))
    related=torch.zeros((len(moves),n))
    targets=[]
    for i,move in enumerate(moves):
        if move not in legal: raise ValueError(f'Illegal candidate: {move}')
        related[i,move_footprint(board,move)]=1
        if move==PASS:
            targets.append(-1); features[i,0]=1; features[i,6]=board.consecutive_passes==1
        else:
            point=parse_point(move,board.size); targets.append(point)
            points,captured,self_captured=board.legal_plays[move]
            stones,libs=string_at(points,point,board.neighbors) if points[point] else ((),())
            joins={board.group_map[p][0] for p in board.neighbors[point]
                   if board.points[p]==(1 if board.turn else -1)}
            features[i]=torch.tensor([0,len(captured)/n,len(self_captured)/n,
                                     min(len(libs),8)/8,len(stones)/n,len(joins)/4,0])
    return dict(node_mask=torch.ones(related.shape[1], dtype=torch.bool), **dict(source=torch.full((len(moves),),-1,dtype=torch.long),
                target=torch.tensor(targets,dtype=torch.long),related=related,features=features))
