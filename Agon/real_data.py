"""Reserved loader for attributable Agon puzzle/human records, not Go's Agon Cup.

No compatible public corpus was found. Users can later register a JSONL file
in Data/Agon/manifest.json: each record contains observation (full root/history),
moves, metadata and category. No synthetic demonstration is supplied here.
"""
import json
from Data.sampling import Audit,entries,record,make_segments,write_segments,iter_rows,cli
from .rules import restore


def build(data,output,max_puzzles=128,max_games=64,seed=1729,fallback_plies=None):
    audit=Audit();sets={}
    for kind,limit in (('puzzle',max_puzzles),('human_game',max_games)):
        records=[]
        for path,entry in entries(data,kind):
            for text in path.read_text(encoding='utf-8').splitlines():
                if len(records)>=limit:break
                try:
                    item=json.loads(text)
                    records.append(record(restore(item['observation']),item['moves'],entry,kind,winner=None,metadata=item.get('metadata',{})))
                except (ValueError,KeyError) as e:audit.reject(path,e)
        sets[kind]=records
    if not any(sets.values()):
        report=dict(status='no_public_corpus_found',segments=0,audit=audit.as_dict())
        write_segments(output,[],report);return report
    seq,report=make_segments(sets['puzzle'],sets['human_game'],restore,lambda b:b.position_key(),seed=seed,fallback_plies=fallback_plies)
    report['audit']=audit.as_dict();write_segments(output,seq,report);return report


def row(board,move,seq):return dict(observation=board.snapshot(),target=move,value=None)


def load_rows(path,split=None):return iter_rows(path,restore,row,split,position_key=lambda b:b.position_key())


if __name__=='__main__':cli('Agon',build,load_rows)
