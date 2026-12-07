"""Evaluate the project's frozen Chess agent through its native rule adapter."""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main(model_name='ProjectHGNN'):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['test'],help='This descriptor evaluates an existing native checkpoint')
    parser.add_argument('--checkpoint','--project-checkpoint',type=Path,default=ROOT/'Chess/report_20261106_full_20261106_204254_881385/elite_01.pt')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--games',type=int,default=6);parser.add_argument('--max-plies',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=2718);parser.add_argument('--opponent',choices=['random','greedy'],default='random')
    args=parser.parse_args()
    if model_name!='ProjectHGNN':parser.error('This recovered bridge supports only the project native Chess descriptor')
    import torch,chess
    from Chess.checkpoints import session_from_checkpoint
    from Chess.replay_rl import forward,snapshot
    from experiment_common import evaluate,resources
    started=time.perf_counter();torch.set_num_threads(1);session=session_from_checkpoint(args.checkpoint)
    class NativeBoard:
        def __init__(self,seed=0,board=None):self.board=chess.Board() if board is None else board
        @property
        def turn(self):return self.board.turn
        @property
        def legal_moves(self):return [] if self.outcome() else [m.uci() for m in self.board.legal_moves]
        def outcome(self):return self.board.outcome(claim_draw=False)
        def push(self,move):self.board.push_uci(move)
        def copy(self):return NativeBoard(board=self.board.copy(stack=True))
    class Agent:
        @torch.no_grad()
        def select_move(self,board):
            logits,_=forward(session.agent,snapshot(board.board))
            return board.legal_moves[int(logits.argmax())]
    result=evaluate(Agent(),NativeBoard,args.output,args.games,args.seed,args.max_plies,args.opponent,'Chess-project-standard-claims-disabled-v1')
    print(json.dumps(dict(model=model_name,report=result,resources=resources(args.output,started)),indent=2))
