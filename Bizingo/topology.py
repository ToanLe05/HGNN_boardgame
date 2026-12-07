"""157-cell topology extracted from pinned official Ludii Bizingo."""
from pathlib import Path
import hashlib,json
_PATH=Path(__file__).with_name('topology_data.json')
_DATA=json.loads(_PATH.read_text(encoding='utf-8'))
N=_DATA['n'];INITIAL=tuple(_DATA['initial']);NAMES=tuple(_DATA['names']);INDEX={n:i for i,n in enumerate(NAMES)}
XY=tuple(map(tuple,_DATA['xy']));PHASE=tuple(_DATA['phase'])
ORTHOGONAL=tuple(tuple(sorted(ns)) for ns in _DATA['orthogonal'])
MOVEMENT=tuple(tuple(sorted(j for j in ns if PHASE[i]==PHASE[j])) for i,ns in enumerate(_DATA['adjacent']))
OUTER=frozenset(_DATA['outer'])
EDGES=tuple((a,b) for a,ns in enumerate(MOVEMENT) for b in ns if a<b)
TOPOLOGY_SHA256=hashlib.sha256(_PATH.read_bytes()).hexdigest()
