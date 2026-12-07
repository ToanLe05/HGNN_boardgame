"""Exact integer axial hex geometry, radius five; no float neighbor inference.

Site ordering matches Ludii hex(6): rows bottom to top, left to right.
"""
from math import sqrt

RADIUS=5
DIRECTIONS=((1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1))
COORDS=tuple((q,r) for r in range(-5,6)
             for q in range(max(-5,-r-5),min(5,-r+5)+1))
INDEX={point:i for i,point in enumerate(COORDS)}
NUM_NODES=len(COORDS)
RINGS=tuple(max(abs(q),abs(r),abs(q+r)) for q,r in COORDS)
CENTER=INDEX[(0,0)]
NEIGHBORS=tuple(tuple(INDEX[(q+dq,r+dr)] for dq,dr in DIRECTIONS if (q+dq,r+dr) in INDEX)
                for q,r in COORDS)
INNER=tuple(i for i,ring in enumerate(RINGS) if ring==1)
OUTER=tuple(i for i,ring in enumerate(RINGS) if ring==5)
XY=tuple((sqrt(3)*(q+r/2),1.5*r) for q,r in COORDS)


def opposite_pairs(site):
    q,r=COORDS[site]
    return tuple((INDEX[(q+dq,r+dr)],INDEX[(q-dq,r-dr)])
                 for dq,dr in DIRECTIONS[:3]
                 if (q+dq,r+dr) in INDEX and (q-dq,r-dr) in INDEX)


def sandwich_targets(site):
    q,r=COORDS[site]
    return tuple((INDEX[(q+dq,r+dr)],INDEX[(q+2*dq,r+2*dr)])
                 for dq,dr in DIRECTIONS
                 if (q+dq,r+dr) in INDEX and (q+2*dq,r+2*dr) in INDEX)
