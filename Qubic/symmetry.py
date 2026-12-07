"""Canonical position groups; targets remain in original published coordinates.

The standard76 line hypergraph has 192 automorphisms, beyond 48 rigid cube
symmetries. A common value permutation commuting with reversal, independent
axis reversals and permutations of axes generate all 192. Ludii56 instead
permits 32 planar symmetries times 24 layer permutations.
"""
from functools import lru_cache
from itertools import permutations, product
from .topology import site, xyz, lines_for

@lru_cache(maxsize=2)
def automorphisms(variant):
    lines_for(variant)
    common = [p for p in permutations(range(4)) if all(p[3-i] == 3-p[i] for i in range(4))]
    result = set()
    if variant == 'standard76':
        for p in common:
            for axes in permutations(range(3)):
                for flips in product((False, True), repeat=3):
                    mapping = []
                    for i in range(64):
                        v = xyz(i)
                        mapping.append(site(*(3-p[v[a]] if f else p[v[a]] for a, f in zip(axes, flips))))
                    result.add(tuple(mapping))
    else:
        planar = set()
        for p in common:
            for swap, fx, fy in product((False, True), repeat=3):
                mapping = []
                for i in range(16):
                    x, y = (i//4, i%4) if swap else (i%4, i//4)
                    mapping.append((3-p[x] if fx else p[x], 3-p[y] if fy else p[y]))
                planar.add(tuple(mapping))
        for mapping in planar:
            for levels in permutations(range(4)):
                result.add(tuple(site(*mapping[i%16], levels[i//16]) for i in range(64)))
    return tuple(sorted(result))

@lru_cache(maxsize=8192)
def _canonical(variant, points, turn):
    occupied = [(i, p) for i, p in enumerate(points) if p]
    def key(mapping):
        a = b = 0
        for i, p in occupied:
            if p == 1:
                a |= 1 << mapping[i]
            else:
                b |= 1 << mapping[i]
        return (a << 64) | b
    return variant, min(key(m) for m in automorphisms(variant)), turn

def canonical_key(board):
    return _canonical(board.variant, board.points, board.turn)
