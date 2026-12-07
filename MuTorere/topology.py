"""Ludii concentric {1 8}: centre=0, cyclic rim=1..8."""
from math import cos,sin,pi
NUM_NODES=9
NEIGHBORS=(tuple(range(1,9)),)+tuple(tuple(sorted((0,1+(i-2)%8,1+i%8))) for i in range(1,9))
EDGES=tuple((i,j) for i,ns in enumerate(NEIGHBORS) for j in ns if i<j)
XY=((0.,0.),)+tuple((cos(i*pi/4),sin(i*pi/4)) for i in range(8))
