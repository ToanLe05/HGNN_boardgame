"""Retry the public AiAi puzzle-report download; assets are NOT policy labels.

TLS verification stays enabled. No full archive, login, scripts or AI matches
are executed. Diagrams require transcription/replay verification before training.
"""
from datetime import datetime,timezone
import hashlib,json
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urljoin,urlsplit,urlunsplit,quote
URL='https://mrraow.com/uploads/AiAiReports/Mu%20Torere/Mu%20Torere.html'

class PuzzleImages(HTMLParser):
    def __init__(self):super().__init__();self.active=False;self.images=[]
    def handle_data(self,data):
        if data.strip()=='Puzzles':self.active=True
    def handle_starttag(self,tag,attrs):
        if self.active and tag in ('h1','h2'):self.active=False
        if self.active and tag=='img':
            src=dict(attrs).get('src')
            if src and src not in self.images:self.images.append(src)

def fetch(folder=None,limit=3_000_000):
    folder=Path(folder or Path(__file__).resolve().parent.parent/'Data/MuTorere');folder.mkdir(parents=True,exist_ok=True)
    path=folder/'manifest.json';manifest=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(game='MuTorere',files=[],raw_bytes=0)
    def read(url,budget):
        parts=urlsplit(url);url=urlunsplit((parts.scheme,parts.netloc,quote(parts.path,safe='/%'),parts.query,''))
        req=Request(url,headers={'User-Agent':'HGNN-boardgame-research/1.0'})
        with urlopen(req,timeout=20) as response:raw=response.read(budget+1)
        if len(raw)>budget:raise ValueError('Sample byte budget exceeded')
        return raw
    def save(name,raw,url,kind):
        target=folder/'raw'/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=raw:raise FileExistsError('Preserve existing sample')
        target.write_bytes(raw);entry=dict(path=str(target.relative_to(folder)),url=url,kind=kind,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),rights='Author AiAi report; no explicit dataset license asserted')
        manifest['files']=[e for e in manifest['files'] if e['path']!=entry['path']]+[entry]
    try:
        raw=read(URL,limit)
        text=raw.decode('utf-8')
        if 'Mu Torere' not in text or 'Puzzles' not in text:raise ValueError('Unexpected report content')
        save('aiai-report.html',raw,URL,'research')
        parser=PuzzleImages();parser.feed(text);remaining=limit-len(raw)
        for i,src in enumerate(parser.images):
            url=urljoin(URL,src)
            if urlsplit(url).hostname!='mrraow.com':continue
            image=read(url,remaining);remaining-=len(image)
            if not image.startswith((b'\x89PNG',b'GIF8',b'\xff\xd8')):raise ValueError('Not a supported image asset')
            save(f'puzzle-asset-{i:02}.bin',image,url,'puzzle_asset')
        manifest['aiai_status']='puzzle_assets_downloaded_not_yet_transcribed'
        manifest['status']='two_source_diagrams_transcribed_verified' if any(e['kind']=='puzzle' for e in manifest['files']) else manifest['aiai_status']
    except Exception as error:
        manifest['aiai_status']='puzzle_source_found_download_blocked'
        manifest['status']='two_source_diagrams_transcribed_verified' if any(e['kind']=='puzzle' for e in manifest['files']) else manifest['aiai_status']
        manifest.setdefault('download_attempts',[]).append(dict(url=URL,utc=datetime.now(timezone.utc).isoformat(),error=f'{type(error).__name__}: {error}'))
    manifest['stored_bytes']=sum(e['bytes'] for e in manifest['files']);manifest['raw_bytes']=sum(e['bytes'] for e in manifest['files'] if not e.get('derived'));path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    return dict(status=manifest['status'],raw_bytes=manifest['raw_bytes'],files=len(manifest['files']))
if __name__=='__main__':print(json.dumps(fetch(),indent=2))
