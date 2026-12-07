"""Re-fetch the checked-in source lock; no downloads on import."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

LOCK=Path(__file__).resolve().parent.parent/'Data/Havannah/manifest.json'
def fetch(output,lock=LOCK):
    manifest=json.loads(Path(lock).read_text(encoding='utf-8'));output=Path(output);output.mkdir(parents=True,exist_ok=True)
    for entry in manifest['files']:
        name=entry['path']
        if Path(name).name!=name:raise ValueError('Lock must contain plain filenames')
        path=output/name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==entry['sha256']:continue
        with urlopen(entry['url'],timeout=45) as stream:content=stream.read(8_000_001)
        if len(content)>8_000_000 or hashlib.sha256(content).hexdigest()!=entry['sha256']:
            raise ValueError('Upstream content changed or exceeded limit: '+name)
        path.write_bytes(content)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return dict(files=len(manifest['files']),raw_bytes=sum(e['bytes'] for e in manifest['files']))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=LOCK.parent);p.add_argument('--lock',type=Path,default=LOCK)
    a=p.parse_args();print(json.dumps(fetch(a.output,a.lock),indent=2))
