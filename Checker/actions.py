"""Full paths are action identities; endpoint-only IDs lose branching captures."""
import torch
from .rules import move_path,move_name,MAX_PATH_LENGTH

BASE_FEATURE_NAMES=('capture','capture_count','king_source','promotion','captured_kings',
                    'path_length','wins_now','draws_now','successor_quiet_clock','successor_repetition')
ACTION_FEATURE_NAMES=BASE_FEATURE_NAMES+tuple(f'path_{i}_{axis}' for i in range(MAX_PATH_LENGTH) for axis in ('row','column'))
ACTION_FEATURE_DIM=len(ACTION_FEATURE_NAMES)


def move_to_action(move):
    # Variable-length tuple, not a colliding from*64+to integer.
    return move_path(move)


def action_to_move(action): return move_name(tuple(action))


def legal_candidates(board): return list(board.legal_moves)


def move_footprint(board,move):
    if move not in board.move_data: raise ValueError('Illegal full path')
    info=board.move_data[move]; return sorted(set(info.path)|set(info.captured))


def encode_candidates(board,moves):
    moves=list(moves); legal=set(board.legal_moves)
    related=torch.zeros((len(moves),64)); features=torch.zeros((len(moves),ACTION_FEATURE_DIM))
    features[:,len(BASE_FEATURE_NAMES):]=-1  # distinguish absent slots from corner a1
    for i,move in enumerate(moves):
        if move not in legal: raise ValueError('Illegal Checker candidate')
        info=board.move_data[move]; after=board.successor(move); outcome=after.outcome()
        related[i,move_footprint(board,move)]=1
        features[i,:len(BASE_FEATURE_NAMES)]=torch.tensor([
            bool(info.captured),len(info.captured)/12,board.points[info.path[0]]>=3,info.promotion,
            sum(board.points[p]>=3 for p in info.captured)/12,len(info.path)/MAX_PATH_LENGTH,
            outcome is not None and outcome.winner==board.turn,
            outcome is not None and outcome.winner is None,min(after.quiet_clock,80)/80,
            min(after.counts[after.position_key()],3)/3])
        for j,node in enumerate(info.path):
            row,col=divmod(node,8); features[i,len(BASE_FEATURE_NAMES)+j*2:len(BASE_FEATURE_NAMES)+j*2+2]=torch.tensor([row/7,col/7])
    return dict(node_mask=torch.ones(related.shape[1], dtype=torch.bool), **dict(source=torch.tensor([move_path(m)[0] for m in moves],dtype=torch.long),
                target=torch.tensor([move_path(m)[-1] for m in moves],dtype=torch.long),
                related=related,features=features))
