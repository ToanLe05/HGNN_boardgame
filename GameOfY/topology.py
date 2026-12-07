"""Triangular Ludii board and attributed Boardspace/Kadon93 graph."""
from functools import lru_cache
import json
from pathlib import Path
MAX_NODES=190
@lru_cache(None)
def geometry(variant='triangle',size=11):
    if variant=='kadon93':
        if size!=9:raise ValueError('Kadon93 has nine points on each boundary')
        d=json.loads((Path(__file__).parent/'kadon93.json').read_text(encoding='utf-8'))
        return tuple(tuple(sorted(a)) for a in d['neighbors']),tuple(tuple(a) for a in d['xy']),tuple(d['edge_masks']),tuple(d['names'])
    if variant!='triangle' or type(size) is not int or not 2<=size<=19:raise ValueError('Expected triangle size2..19 or kadon93 size9')
    cells=[(r,c) for r in range(size) for c in range(r+1)];index={p:i for i,p in enumerate(cells)}
    ns=tuple(tuple(sorted(index[q] for q in ((r,c-1),(r,c+1),(r-1,c-1),(r-1,c),(r+1,c),(r+1,c+1)) if q in index)) for r,c in cells)
    xy=tuple((.5+(c-r/2)/(size-1),r/(size-1)) for r,c in cells)
    masks=tuple((1 if c==0 else 0)|(2 if c==r else 0)|(4 if r==size-1 else 0) for r,c in cells)
    return ns,xy,masks,tuple(f'{chr(97+c)}{r+1}' for r,c in cells)
