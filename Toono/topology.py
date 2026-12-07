"""Pinned 17-site graph extracted from the project's official Ludii resource."""
from pathlib import Path
from collections import deque
import hashlib,json
_PATH=Path(__file__).with_name('topology_data.json')
_DATA=json.loads(_PATH.read_text(encoding='utf-8'))
NAMES=tuple(_DATA['names']);INDEX={name:i for i,name in enumerate(NAMES)}
N=_DATA['n'];INITIAL=tuple(_DATA['initial']);XY=tuple(map(tuple,_DATA['xy']))
ADJACENT=tuple(tuple(sorted(row)) for row in _DATA['adjacent'])
EDGES=tuple((a,b) for a,row in enumerate(ADJACENT) for b in row if a<b)
DISTANCE=[];PATHS={}
for source in range(N):
    distances=[N]*N;distances[source]=0;queue=deque([source])
    while queue:
        a=queue.popleft()
        for b in ADJACENT[a]:
            if distances[b]>distances[a]+1:distances[b]=distances[a]+1;queue.append(b)
    DISTANCE.append(tuple(distances))
    for target in range(N):
        if distances[target]!=3:continue
        paths=[]
        def walk(path):
            a=path[-1]
            if len(path)==4:
                if a==target:paths.append(tuple(path))
                return
            for b in ADJACENT[a]:
                if b not in path:walk([*path,b])
        walk([source]);PATHS[source,target]=tuple(paths)
DISTANCE=tuple(DISTANCE)
JUMPS=tuple(tuple(i for i,d in enumerate(row) if d==3) for row in DISTANCE)
TOPOLOGY_SHA256=hashlib.sha256(_PATH.read_bytes()).hexdigest()
RULES_SHA256=hashlib.sha256(Path(__file__).with_name('Toono.lud').read_bytes()).hexdigest()
