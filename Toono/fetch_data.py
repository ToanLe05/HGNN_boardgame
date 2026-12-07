"""Fetch two public Ludii random-engine trials, preserving attribution and hashes."""
import argparse,hashlib,json,urllib.request
from pathlib import Path
BASE='https://raw.githubusercontent.com/Ludeme/Ludii/39750955b895744ae53f1c548fc4689720426732/Player/res/random_trials/board/war/replacement/eliminate/all/Toono/'
FILES=[('RandomTrial_0.txt','da906107fd36065c6ce191eb782ba8963a5fbd0f0db5b2c9d3e4fdd39205f972'),
       ('RandomTrial_1.txt','0cace546567a0ada47e53db826a2175fe8aace8279e68a2d304f1f6f809c2011')]

REFERENCES=[('SOURCE_LICENSE.txt', 'https://raw.githubusercontent.com/Ludeme/Ludii/master/LICENSE', '4df6ab128c14cfffb75cb255983b5753c7ea50e0653aa7f151a70c7fe6ba6632'), ('Toono-portal.lud', 'https://ludii.games/lud/games/Toono.lud', 'f7b3129ab979d9a85dcb7080c0b369f6a6dab63681926325f4a8b4d2fbad70df')]

def fetch(folder=None):
    folder=Path(folder or Path(__file__).resolve().parents[1]/'Data/Toono');folder.mkdir(parents=True,exist_ok=True);files=[]
    for name,digest in FILES:
        path=folder/name
        if path.exists():data=path.read_bytes()
        else:
            req=urllib.request.Request(BASE+name,headers={'User-Agent':'HGNN-Toono-research'})
            with urllib.request.urlopen(req,timeout=45) as response:data=response.read(2_000_001)
            if len(data)>2_000_000:raise ValueError('Download exceeds per-file limit')
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Unexpected source hash: '+name)
        if not path.exists():path.write_bytes(data)
        files.append(dict(path=name,kind='engine_game',url=BASE+name,sha256=digest,bytes=len(data),
            authors='Ludeme / Digital Ludeme Project',license='Repository license CC BY-NC-ND 4.0; raw retained unmodified, see SOURCE_LICENSE.txt',
            human=False,policy='random',ludii_version='1.3.0'))
    for name,url,digest in REFERENCES:
        path=folder/name
        data=path.read_bytes() if path.exists() else urllib.request.urlopen(url,timeout=45).read(2_000_001)
        if len(data)>2_000_000 or hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Reference changed: '+name)
        if not path.exists():path.write_bytes(data)
        files.append(dict(path=name,kind='reference',url=url,sha256=digest,bytes=len(data)))
    manifest=dict(game='Toono',fetched_on='2026-11-12',files=files,puzzles=0,human_games=0,
        engine_games=2,raw_bytes=sum(f['bytes'] for f in files if f['kind']=='engine_game'),
        source_repository='https://github.com/Ludeme/Ludii',source_commit='39750955b895744ae53f1c548fc4689720426732',
        source_license='https://github.com/Ludeme/Ludii/blob/master/LICENSE',
        limitation='Two natural-end random-engine games; observed outcomes are not minimax/expert labels. Only two source groups: train/validation, no independent test.')
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path);a=p.parse_args();print(json.dumps(fetch(a.output),indent=2))
