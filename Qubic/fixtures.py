"""Bounded generated draw fixtures, separate from all downloaded corpora."""
from functools import lru_cache
import math,random
from .topology import lines_for
from .rules import move_name
@lru_cache(None)
def draw_moves(variant='ludii56'):
    rng=random.Random(4301);lines=lines_for(variant)
    def bad(points):return [line for line in lines if len({points[i] for i in line})==1]
    for restart in range(32):
        points=[1]*32+[2]*32;rng.shuffle(points);errors=bad(points)
        for step in range(6000):
            if not errors:
                a=[i for i,p in enumerate(points) if p==1];b=[i for i,p in enumerate(points) if p==2]
                return tuple(move_name(i) for pair in zip(a,b) for i in pair)
            a=rng.choice(rng.choice(errors));b=rng.choice([i for i,p in enumerate(points) if p!=points[a]])
            points[a],points[b]=points[b],points[a];after=bad(points);temperature=max(.05,1-step/6000)
            if len(after)<=len(errors) or rng.random()<math.exp((len(errors)-len(after))/temperature):errors=after
            else:points[a],points[b]=points[b],points[a]
    raise RuntimeError('Draw fixture search budget exhausted')
