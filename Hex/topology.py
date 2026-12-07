"""Rhombus cells: row-major, six edge-sharing neighbours."""
from functools import lru_cache
@lru_cache(None)
def neighbors(size):
    return tuple(tuple(sorted((r+dr)*size+c+dc for dr,dc in
        ((-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0))
        if 0<=r+dr<size and 0<=c+dc<size)) for r in range(size) for c in range(size))

