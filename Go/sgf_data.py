"""SGF main-line import with explicit rules/value provenance and setup history."""
from sgfmill import sgf
import hashlib
from .rules import Board,point_name
def board_from_root(root,allow_missing_komi=False):
    size=int(root.get('SZ'))
    if not root.has_property('KM') and not allow_missing_komi:raise ValueError('Missing komi; do not infer a value label')
    komi=float(root.get('KM')) if root.has_property('KM') else 0.
    black,white,empty=root.get_setup_stones()
    if empty:raise ValueError('Root AE setup is unsupported')
    setup=[(r*size+c,p) for stones,p in ((black,1),(white,-1)) for r,c in stones]
    turn=(root.get('PL')=='b') if root.has_property('PL') else len(black)<2
    return Board(size,komi,setup,turn)
def apply_node(board,node):
    if any(node.has_property(k) for k in ('AB','AW','AE')):raise ValueError('Mid-game setup would discard history')
    color,point=node.get_move()
    if color is None:return None
    if (color=='b')!=board.turn:raise ValueError('SGF move has wrong player')
    move='pass' if point is None else point_name(point[0]*board.size+point[1],board.size)
    board.push(move);return move
def import_game(data):
    game=sgf.Sgf_game.from_bytes(data);root=game.get_root();board=board_from_root(root);rows=[]
    result=root.get('RE') if root.has_property('RE') else ''
    winner=True if result.upper().startswith('B+') else False if result.upper().startswith('W+') else None
    rules=root.get('RU').lower().replace(' ','').replace('-','') if root.has_property('RU') else ''
    compatible=rules=='tromptaylor';group=hashlib.sha256(data).hexdigest()
    for node in game.get_main_sequence()[1:]:
        before=board.snapshot();turn=board.turn;move=apply_node(board,node)
        if move is None:continue
        value=(1 if winner==turn else -1) if compatible and winner is not None else 0 if compatible and result in ('0','Draw') else None
        rows.append(dict(game_id=group,observation=before,target=move,value=value,source_metadata=dict(rules=root.get('RU') if root.has_property('RU') else None,result=result)))
    return rows
