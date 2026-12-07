"""CheckerBoard DLL bridge, using the position returned by getmove()."""
import ctypes
import os
from pathlib import Path

from opponents import one_file

PIECE_FROM_PROJECT = (0, 6, 5, 10, 9)
PIECE_TO_PROJECT = {code: piece for piece, code in enumerate(PIECE_FROM_PROJECT)} | {16: 0}
BoardArray = (ctypes.c_int * 8) * 8


class CheckerBoardDll:
    def __init__(self, spec):
        self.spec = spec
        self.library = None
        self.search = None

    def start(self, seat):
        self.path = one_file(self.spec["binary"])
        self.search_path = os.add_dll_directory(str(self.path.parent))
        self.library = ctypes.WinDLL(str(self.path))
        self.search = self.library.getmove
        self.search.argtypes = [BoardArray, ctypes.c_int, ctypes.c_double, ctypes.c_char_p,
                                ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                ctypes.c_void_p]
        self.search.restype = ctypes.c_int
        self.fresh = True

    def select(self, board, history, legal):
        cells = BoardArray()
        for index, piece in enumerate(board.points):
            y, x = divmod(index, 8)
            cells[x][y] = PIECE_FROM_PROJECT[piece]
        status_text = ctypes.create_string_buffer(1024)
        stop = ctypes.c_int(0)
        move_data = (ctypes.c_int * 256)()
        previous = Path.cwd()
        try:
            os.chdir(self.path.parent)
            self.search(cells, 2 if board.turn else 1, self.spec["seconds"], status_text,
                        ctypes.byref(stop), 3 if self.fresh else 2, 0, move_data)
        finally:
            os.chdir(previous)
        self.fresh = False
        points = tuple(PIECE_TO_PROJECT[cells[x][y]] for y in range(8) for x in range(8))
        matches = [move for move in legal if board.successor(move).points == points]
        if len(matches) != 1:
            raise ValueError(f"DLL position has {len(matches)} matching full legal turns")
        return matches[0]

    def close(self):
        if self.library is not None:
            import _ctypes

            _ctypes.FreeLibrary(self.library._handle)
            self.library = None
        if hasattr(self, "search_path"):
            self.search_path.close()
