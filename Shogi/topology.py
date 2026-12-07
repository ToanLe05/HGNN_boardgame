"""81 board-square nodes plus fourteen persistent owner/type hand-slot nodes."""
from .rules import HAND_TYPES
BOARD_NODES=81
NUM_NODES=95


def hand_node(sente,kind):
    if type(sente) is not bool or kind not in HAND_TYPES: raise ValueError('Invalid hand owner/type')
    return 81+(0 if sente else 7)+HAND_TYPES.index(kind)
