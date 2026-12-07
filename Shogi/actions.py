"""Distinct USI board moves, promotions, typed drops and entering-king actions."""
from math import gcd
import torch
from .rules import parse_move,GLOBAL_ACTIONS,DECLARE_WIN,DECLARE_DRAW,HAND_TYPES,BOARD_TYPES
from .topology import NUM_NODES,hand_node

BASE_FEATURE_NAMES=('promotion','drop','capture','gives_check','captures_promoted','source_promoted',
                    'source_in_zone','target_in_zone','declare_win','declare_draw','successor_repetition','own_hand_after')
ACTION_FEATURE_NAMES=BASE_FEATURE_NAMES+tuple('drop_'+k for k in HAND_TYPES)+tuple('capture_'+k for k in HAND_TYPES)+tuple('moving_'+k for k in BOARD_TYPES)
ACTION_FEATURE_DIM=len(ACTION_FEATURE_NAMES)


def move_to_action(move):
    parse_move(move); return move


def action_to_move(action):
    parse_move(action); return action


def legal_candidates(board): return list(board.legal_moves)


def candidate_endpoints(board,move):
    source,target,drop,_=parse_move(move)
    return (hand_node(board.turn,drop),target) if drop else (source,target)


def move_footprint(board,move):
    if move in GLOBAL_ACTIONS: return list(range(NUM_NODES))
    source,target,drop,_=parse_move(move)
    nodes={target}
    if drop: nodes.add(hand_node(board.turn,drop))
    else:
        nodes.add(source); sr,sc=divmod(source,9); tr,tc=divmod(target,9)
        steps=gcd(abs(tr-sr),abs(tc-sc))
        for j in range(1,steps): nodes.add((sr+(tr-sr)*j//steps)*9+sc+(tc-sc)*j//steps)
        captured=board.pieces.get(target)
        if captured: nodes.add(hand_node(board.turn,captured.lstrip('+').upper()))
    return sorted(nodes)


def encode_candidates(board,moves):
    moves=list(moves); legal=set(board.legal_moves)
    features=torch.zeros((len(moves),ACTION_FEATURE_DIM)); related=torch.zeros((len(moves),NUM_NODES))
    counts=board.repetition_counts()
    for i,move in enumerate(moves):
        if move not in legal: raise ValueError('Illegal Shogi candidate')
        source,target,drop,promote=parse_move(move); after=board.successor(move)
        captured=board.pieces.get(target) if target>=0 and not drop else None
        moving=drop if drop else board.pieces[source].upper() if source>=0 else None
        in_zone=lambda node: node>=0 and (node//9>=6 if board.turn else node//9<=2)
        repeats=counts[after.position_key()]+(0 if move in GLOBAL_ACTIONS else 1)
        features[i,:len(BASE_FEATURE_NAMES)]=torch.tensor([
            promote,bool(drop),captured is not None,after.is_check() if move not in GLOBAL_ACTIONS else False,
            bool(captured and captured.startswith('+')),bool(moving and moving.startswith('+')),
            in_zone(source),in_zone(target),move==DECLARE_WIN,move==DECLARE_DRAW,min(repeats,4)/4,
            sum(after.hands[0 if board.turn else 1])/38])
        if drop: features[i,len(BASE_FEATURE_NAMES)+HAND_TYPES.index(drop)]=1
        if captured: features[i,len(BASE_FEATURE_NAMES)+7+HAND_TYPES.index(captured.lstrip('+').upper())]=1
        if moving: features[i,len(BASE_FEATURE_NAMES)+14+BOARD_TYPES.index(moving)]=1
        related[i,move_footprint(board,move)]=1
    endpoints=[candidate_endpoints(board,m) for m in moves]
    return dict(node_mask=torch.ones(related.shape[1], dtype=torch.bool), **dict(source=torch.tensor([p[0] for p in endpoints],dtype=torch.long),
                target=torch.tensor([p[1] for p in endpoints],dtype=torch.long),related=related,features=features))
