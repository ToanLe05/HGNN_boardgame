"""Explicit generated tactics; these are not downloaded game records."""
from .rules import Board,move_name
from .topology import N,JUMPS
def capture_fixture(player=1):
    points=[0]*N;a=0;b=JUMPS[a][0];points[a]=player;points[b]=3-player
    return Board(points,turn=player==1),move_name(a,b)
def tactical_fixtures():
    result=[('terminal_p1',*capture_fixture(1)),('terminal_p2',*capture_fixture(2))]
    p=[0]*N;p[0]=p[2]=1;p[1]=p[9]=2
    result.append(('occupied_intermediates',Board(p),move_name(0,9)))
    return result
