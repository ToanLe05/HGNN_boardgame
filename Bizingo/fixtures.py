"""Generated tactical fixtures for verification, never downloaded human data."""
from .rules import Board,owner,move_name
from .topology import N,PHASE,ORTHOGONAL,MOVEMENT,OUTER

def _fill(pieces,player,count=3,avoid=()):
    for i in range(N):
        if sum(owner(p)==player for p in pieces)>=count:break
        if not pieces[i] and PHASE[i]==2-player and i not in avoid:pieces[i]=player

def capture_fixture(captain=False,with_captain=False,edge=False,player=1):
    for victim in range(N):
        if PHASE[victim]!=player-1 or (victim in OUTER)!=edge:continue
        around=ORTHOGONAL[victim]
        if len(around)!=(2 if edge and player==1 else 3):continue
        for target in around:
            source=next((s for s in MOVEMENT[target] if s not in around),None)
            if source is None:continue
            pieces=[0]*N;pieces[victim]=(3-player)+2 if captain else 3-player
            for j in around:
                if j!=target:pieces[j]=player
            if with_captain:pieces[next(j for j in around if j!=target)]=player+2
            pieces[source]=player
            avoid={source,target,victim,*around,*ORTHOGONAL[target]}
            _fill(pieces,player,avoid=avoid);_fill(pieces,3-player,avoid=avoid)
            return Board(pieces,turn=player==1),move_name(source,target)
    raise AssertionError('No capture fixture')

def suicide_fixture(capture_priority=False):
    for target in range(N):
        if PHASE[target]!=1 or len(ORTHOGONAL[target])!=3:continue
        for source in MOVEMENT[target]:
            pieces=[0]*N;pieces[source]=1
            for j in ORTHOGONAL[target]:pieces[j]=2
            if capture_priority:
                victim=next((j for j in ORTHOGONAL[target] if len(ORTHOGONAL[j])==3 and j not in OUTER and source not in ORTHOGONAL[j]),None)
                if victim is None:continue
                for j in ORTHOGONAL[victim]:
                    if j!=target:pieces[j]=1
            avoid={target,source,*ORTHOGONAL[target]}
            _fill(pieces,1,avoid=avoid)
            return Board(pieces),move_name(source,target)
    raise AssertionError('No suicide fixture')

def multi_capture_fixture():
    for target in range(N):
        if PHASE[target]!=1:continue
        victims=[j for j in ORTHOGONAL[target] if j not in OUTER and len(ORTHOGONAL[j])==3]
        if len(victims)<2:continue
        victims=victims[:2];supports={j for v in victims for j in ORTHOGONAL[v] if j!=target}
        source=next((j for j in MOVEMENT[target] if j not in supports),None)
        if source is None:continue
        pieces=[0]*N;pieces[source]=1
        for j in supports:pieces[j]=1
        for j in victims:pieces[j]=2
        _fill(pieces,2,avoid={target,source,*supports,*ORTHOGONAL[target]})
        return Board(pieces),move_name(source,target)
    raise AssertionError('No multi-capture fixture')

def tactical_fixtures():
    return [('soldier',*capture_fixture()),('captain_immune',*capture_fixture(captain=True)),
        ('captain_captured',*capture_fixture(captain=True,with_captain=True)),
        ('edge_immune',*capture_fixture(edge=True)),('edge_captured',*capture_fixture(edge=True,with_captain=True)),
        ('p2_outer',*capture_fixture(edge=True,player=2)),('suicide',*suicide_fixture()),
        ('capture_priority',*suicide_fixture(capture_priority=True)),('multi_capture',*multi_capture_fixture())]
