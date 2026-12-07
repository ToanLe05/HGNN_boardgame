"""Fetch two public Ludii random-engine trials, preserving attribution and hashes."""
import argparse,hashlib,json,urllib.request
from pathlib import Path
BASE='https://raw.githubusercontent.com/Ludeme/Ludii/39750955b895744ae53f1c548fc4689720426732/Player/res/random_trials/board/war/custodial/Bizingo/'
FILES=[('RandomTrial_0.txt','088ba5e0eaeef1f0a36be377a80ffac5fbea2e580e79665ed6c00346f4d63ba9'),
       ('RandomTrial_1.txt','6a3f5f67c6d2ecebea9d57c7e07d0ae616fea9534ead6ea3ba06b614e86a46a2')]

REFERENCES=[('SOURCE_LICENSE.txt', 'https://raw.githubusercontent.com/Ludeme/Ludii/master/LICENSE', '4df6ab128c14cfffb75cb255983b5753c7ea50e0653aa7f151a70c7fe6ba6632'), ('Bizingo-portal.lud', 'https://ludii.games/lud/games/Bizingo.lud', '90ada6ee82d7132ab2556413eb4cd22c1b0fda297661c6d6ef7be81cd17d691e')]

def fetch(folder=None):
    folder=Path(folder or Path(__file__).resolve().parents[1]/'Data/Bizingo');folder.mkdir(parents=True,exist_ok=True);files=[]
    for name,digest in FILES:
        path=folder/name
        if path.exists():data=path.read_bytes()
        else:
            req=urllib.request.Request(BASE+name,headers={'User-Agent':'HGNN-Bizingo-research'})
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
    manifest=dict(game='Bizingo',fetched_on='2026-11-12',files=files,puzzles=0,human_games=0,
        engine_games=2,raw_bytes=sum(f['bytes'] for f in files if f['kind']=='engine_game'),
        source_repository='https://github.com/Ludeme/Ludii',source_commit='39750955b895744ae53f1c548fc4689720426732',
        source_license='https://github.com/Ludeme/Ludii/blob/master/LICENSE',
        limitation='Both trials end at TurnLimit: policy-only, not draws. Two source groups support train/validation only.')
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path);a=p.parse_args();print(json.dumps(fetch(a.output),indent=2))
