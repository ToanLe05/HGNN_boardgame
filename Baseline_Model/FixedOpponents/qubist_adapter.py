"""Call the intact Qubist 0.6 library with project Qubic coordinates."""
from ctypes import CDLL, c_int, c_void_p

from opponents import one_file


class Qubist:
    def __init__(self, spec):
        self.spec = spec
        self.board = None
        self.library = CDLL(str(one_file(spec["binary"])))
        bindings = {
            "qb_new_qube": (c_void_p, []),
            "qb_free_qube": (None, [c_void_p]),
            "qb_make_move": (c_int, [c_void_p, c_int]),
            "qb_make_comp_move": (c_int, [c_void_p]),
            "qb_set_difficulty": (None, [c_void_p, c_int]),
            "qb_game_over": (c_void_p, [c_void_p]),
            "qb_get_row": (c_void_p, [c_void_p, c_int]),
            "qb_get_square_from_row": (c_void_p, [c_void_p, c_int]),
            "qb_get_square_num": (c_int, [c_void_p]),
        }
        for name, (result, args) in bindings.items():
            function = getattr(self.library, name)
            function.restype = result
            function.argtypes = args

    def start(self, seat):
        from Qubic.topology import WINNING_LINES

        self.board = self.library.qb_new_qube()
        lines = {
            frozenset(self.library.qb_get_square_num(self.library.qb_get_square_from_row(
                self.library.qb_get_row(self.board, row), column)) for column in range(4))
            for row in range(76)
        }
        if lines != {frozenset(line) for line in WINNING_LINES}:
            raise ValueError("Qubist native line coordinates differ from standard76")
        self.library.qb_set_difficulty(self.board, self.spec["difficulty"])
        if seat == 1 and not self.library.qb_make_move(self.board, -1):
            raise ValueError("Qubist did not accept its documented computer-first switch")
        self.cursor = 0

    def select(self, board, history, legal):
        from Qubic.rules import move_name, move_site

        for move in history[self.cursor:]:
            if not self.library.qb_make_move(self.board, move_site(move)):
                raise ValueError(f"Qubist rejected project move {move}")
        if self.library.qb_game_over(self.board):
            raise ValueError("Qubist thinks a live project game has already ended")
        selected = self.library.qb_make_comp_move(self.board)
        self.cursor = len(history) + 1
        return move_name(selected)

    def close(self):
        if self.board is not None:
            self.library.qb_free_qube(self.board)
            self.board = None
