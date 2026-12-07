"""SGF demonstrations and explicitly marked correct puzzle variations."""
from sgfmill import sgf
import re
from .rules import Board,restore
from .sgf_data import board_from_root,apply_node
from Data.sampling import record,iter_rows,entries,make_segments,write_segments,Audit,cli
def parse(data,entry,category):
    game=sgf.Sgf_game.from_bytes(data);root=game.get_root();initial=board_from_root(root,allow_missing_komi=category=='puzzle')
    missing=not root.has_property('KM');paths=[]
    def walk(node,path):
        comment=node.get('C') if node.has_property('C') else ''
        if re.search(r'\b(correct|right)\b',comment,re.I):paths.append(path)
        for child in node:walk(child,[*path,child])
    if category=='puzzle':
        walk(root,[])
        if len(paths)!=1:raise ValueError('Need one explicit correct/right puzzle branch')
        nodes=paths[0]
    else:nodes=game.get_main_sequence()[1:]
    b=initial.copy();moves=[]
    for node in nodes:
        move=apply_node(b,node)
        if move is not None:moves.append(move)
    result=root.get('RE') if root.has_property('RE') else ''
    winner=True if result.upper().startswith('B+') else False if result.upper().startswith('W+') else None
    return record(initial,moves,entry,category,winner=None if category=='puzzle' else winner,
                  metadata=dict(komi_missing_policy_only_default=missing,rules=root.get('RU') if root.has_property('RU') else None,result=result))
def row(board,move,seq):
    meta=seq.get('metadata',{});rules=str(meta.get('rules','')).lower().replace('-','').replace(' ','');winner=seq.get('winner')
    known=seq['kind']!='puzzle' and rules=='tromptaylor' and winner is not None
    return dict(observation=board.snapshot(),target=move,value=(1 if winner==board.turn else -1) if known else None)
def load_rows(path,split=None):return iter_rows(path,restore,row,split,position_key=lambda b:b.position_key())
def build(data,output,max_puzzles=128,max_games=64,seed=1729,fallback_plies=None):
    sets={'puzzle':[],'human_game':[]};audit=Audit()
    for kind,limit in [('puzzle',max_puzzles),('human_game',max_games)]:
        for path,entry in entries(data,kind):
            if len(sets[kind])>=limit:break
            try:sets[kind].append(parse(path.read_bytes(),entry,kind))
            except ValueError as exc:audit.reject(path,exc)
    seq,report=make_segments(sets['puzzle'],sets['human_game'],restore,lambda b:b.position_key(),seed,fallback_plies);report['audit']=audit.as_dict();write_segments(output,seq,report);return report
if __name__=='__main__':cli('Go',build,load_rows)
