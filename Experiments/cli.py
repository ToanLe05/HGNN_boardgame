"""JSON configuration and explicit nested overrides for native game runners."""
from pathlib import Path
import argparse,json
from .config import configuration,merge
def main(game,defaults=None):
    parser=argparse.ArgumentParser(description='Supervised, self-play/SAC, evolution and held-out evaluation')
    parser.add_argument('--config',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--set',action='append',default=[]);parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args();settings=dict(defaults or {})
    if args.config:settings=merge(settings,json.loads(args.config.read_text(encoding='utf-8')))
    for override in args.set:
        if '=' not in override:parser.error('--set requires section.key=JSON')
        name,value=override.split('=',1)
        try:value=json.loads(value)
        except json.JSONDecodeError:value=value
        current=settings;parts=name.split('.')
        for key in parts[:-1]:current=current.setdefault(key,{})
        current[parts[-1]]=value
    if args.output:settings['output']=str(args.output)
    cfg=configuration(game,settings)
    if args.dry_run:print(json.dumps(cfg,indent=2));return cfg
    from .runner import run_game
    return run_game(game,cfg)
