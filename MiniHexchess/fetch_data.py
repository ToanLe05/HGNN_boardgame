"""Re-fetch locked Green Chess source bytes; missing full inventories stay explicit."""
from pathlib import Path
import argparse,json
from Data.fetch import fetch_game
ROOT=Path(__file__).resolve().parents[1]/'Data/MiniHexchess'
def fetch(output=ROOT,lock=None,verify_only=False):return fetch_game('MiniHexchess',output,lock,verify_only)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT);p.add_argument('--lock',type=Path);p.add_argument('--verify-only',action='store_true');a=p.parse_args();r=fetch(a.output,a.lock,a.verify_only);print(json.dumps(r,indent=2));return bool(r['missing'])
if __name__=='__main__':raise SystemExit(main())
