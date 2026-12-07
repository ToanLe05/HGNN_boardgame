from pathlib import Path
import sys
sys.pycache_prefix=str(Path(__file__).resolve().parent.parent/'runtime/pycache')
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from native_engine_bridge import main
if __name__=='__main__':main('ProjectHGNN')
