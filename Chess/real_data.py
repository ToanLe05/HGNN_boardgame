"""Lichess puzzle CSV + historical human PGNs -> matched supervised sequences."""
import csv
import io
import re
import chess
import chess.pgn
from Data.sampling import Audit,entries,record,make_segments,write_segments,iter_rows,cli


class Board(chess.Board):
    def snapshot(self):return dict(fen=self.root().fen(),history=[m.uci() for m in self.move_stack])


def restore(root):
    board=Board(root['fen'])
    for move in root['history']:board.push_uci(move)
    return board


def key(board):return ' '.join(board.fen().split()[:4])


def build(data,output,max_puzzles=128,max_games=64,seed=1729,fallback_plies=None):
    puzzles=[];humans=[];audit=Audit()
    for path,entry in entries(data,'puzzle'):
        if path.suffix!='.csv':continue
        for item in csv.DictReader(io.StringIO(path.read_text(encoding='utf-8'))):
            if len(puzzles)>=max_puzzles:break
            try:
                moves=item['Moves'].split();board=Board(item['FEN'])
                if not board.is_valid():raise ValueError('Invalid puzzle FEN')
                board.push_uci(moves[0])  # Lichess first move sets up the problem, not a solution label.
                puzzles.append(record(board,moves[1:],entry,'puzzle',winner=None,
                    metadata=dict(puzzle_id=item['PuzzleId'],game_url=item['GameUrl'],themes=item['Themes'],setup_uci=moves[0])))
            except (ValueError,KeyError,IndexError) as e:audit.reject(str(path)+':'+item.get('PuzzleId','?'),e)
    for path,entry in entries(data,'human_game'):
        with path.open(encoding='utf-8-sig',errors='strict') as stream:
            while len(humans)<max_games:
                game=chess.pgn.read_game(stream)
                if game is None:break
                try:
                    h=dict(game.headers)
                    if game.errors:raise ValueError('PGN parser reported errors')
                    if h.get('Variant','Standard') not in ('Standard','Chess'):raise ValueError('Not standard chess')
                    players=h.get('White','')+' '+h.get('Black','')
                    if not h.get('White') or not h.get('Black') or re.search(r'computer|stockfish|fritz|engine|crafty|chessmaster',players,re.I):raise ValueError('Not two named human players')
                    if h.get('Result') not in ('1-0','0-1','1/2-1/2'):raise ValueError('Unfinished game')
                    board=Board(game.board().fen()); moves=[m.uci() for m in game.mainline_moves()]
                    winner=True if h['Result']=='1-0' else False if h['Result']=='0-1' else None
                    humans.append(record(board,moves,entry,'human_game',winner=winner,validate_winner=True,metadata=h))
                except ValueError as e:audit.reject(path,e)
    seq,report=make_segments(puzzles,humans,restore,key,seed=seed,fallback_plies=fallback_plies)
    report['audit']=audit.as_dict();write_segments(output,seq,report);return report


def row(board,move,seq):
    snapshot=board.snapshot();value=None
    if seq['kind']!='puzzle':value=0 if seq['winner'] is None else 1 if seq['winner']==board.turn else -1
    return dict(**snapshot,target=move,value=value,group=seq['game_id'],
                id=seq['sequence_id']+'-'+str(len(board.move_stack)),teacher_cp=None)


def load_rows(path,split=None):return iter_rows(path,restore,row,split,position_key=key)


if __name__=='__main__':cli('Chess',build,load_rows)
