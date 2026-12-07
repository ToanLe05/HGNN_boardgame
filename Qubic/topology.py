"""All 76 straight four-cell lines and the separate official Ludii56 subset."""
from functools import lru_cache
from itertools import product
def xyz(i):return i%4,(i//4)%4,i//16
def index(x,y,z):return z*16+y*4+x
def _lines():
    result=set()
    for direction in product((-1,0,1),repeat=3):
        if direction==(0,0,0) or next(d for d in direction if d)!=1:continue
        for start in product(range(4),repeat=3):
            points=[tuple(start[j]+k*direction[j] for j in range(3)) for k in range(4)]
            if all(all(0<=v<4 for v in p) for p in points):result.add(tuple(sorted(index(*p) for p in points)))
    return tuple(sorted(result))
LINES=_lines()
LUDII_LINES=tuple(line for line in LINES if len({xyz(i)[0] for i in line})==1 and len({xyz(i)[1] for i in line})==1 or len({xyz(i)[2] for i in line})==1)
NODE_TO_LUDII=tuple(i+4*(i//16) for i in range(64))
LUDII_TO_NODE={site:node for node,site in enumerate(NODE_TO_LUDII)}
def winning_lines(variant='standard76'):
    if variant not in ('standard76','ludii56'):raise ValueError('Unknown Qubic variant')
    return LINES if variant=='standard76' else LUDII_LINES
@lru_cache(None)
def lines_by_site(variant='standard76'):
    return tuple(tuple(line for line in winning_lines(variant) if i in line) for i in range(64))
LINES_BY_SITE=lines_by_site()
assert len(LINES)==76 and len(LUDII_LINES)==56

site=index
lines_for=winning_lines
WINNING_LINES=LINES
