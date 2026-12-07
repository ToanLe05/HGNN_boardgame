"""Portable evaluation for native baseline wrappers; truncations remain unscored."""
from pathlib import Path
import json,os,random,time

def resources(output,started,**metadata):
    cpu=os.times();peak=None
    try:
        import resource
    except ImportError:
        pass  # This optional measurement is explicitly null on Windows.
    else:
        import sys
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform!='darwin':peak*=1024
    result=dict(wall_seconds_including_load_warmup=time.perf_counter()-started,
        cpu_user_seconds=cpu.user,cpu_system_seconds=cpu.system,peak_rss_bytes=peak,
        peak_rss_status='measured' if peak is not None else 'unavailable_on_this_platform',**metadata)
    folder=Path(output);folder.mkdir(parents=True,exist_ok=True)
    (folder/'resources.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

def evaluate(agent,board_factory,output,games=6,seed=2718,max_plies=1000,
             opponent='random',game_name='native game'):
    if type(games)is not int or games<2 or games%2 or type(max_plies)is not int or max_plies<1:
        raise ValueError('Use a positive even game count and positive ply budget')
    if opponent not in ('random','greedy'):raise ValueError('Unknown opponent')
    folder=Path(output)
    if folder.exists() and any(folder.iterdir()):raise FileExistsError('Use a fresh output directory')
    from hgnn_boardgame.metrics import match_summary
    records=[]
    for index in range(games):
        pair_seed=seed+index//2;board=board_factory(seed=pair_seed);seat=index%2==0;rng=random.Random(pair_seed);moves=[];started=time.perf_counter()
        for _ in range(max_plies):
            if board.outcome()is not None:break
            legal=list(board.legal_moves)
            if not legal:raise RuntimeError('Nonterminal native game has no legal actions')
            if bool(board.turn)==seat:move=agent.select_move(board)
            elif opponent=='random':move=rng.choice(legal)
            else:
                # Generic greedy has an explicit, narrow definition: take an
                # immediate win when available, otherwise sample uniformly.
                wins=[]
                for name in legal:
                    child=board.copy();child.push(name);outcome=child.outcome()
                    if outcome is not None and outcome.winner==bool(board.turn):wins.append(name)
                move=rng.choice(wins or legal)
            if move not in legal:raise ValueError('Baseline emitted an illegal action: '+str(move))
            board.push(move);moves.append(move)
        outcome=board.outcome();finished=outcome is not None
        reward=None if not finished else 0 if outcome.winner is None else 1 if outcome.winner==seat else -1
        records.append(dict(seat=seat,reward=reward,opponent=opponent,opening=str(pair_seed),environment_steps=len(moves),
            game=dict(finished=finished,truncated=not finished,moves=moves,elapsed_seconds=time.perf_counter()-started)))
    report=dict(game=game_name,seed=seed,max_plies=max_plies,opponent=opponent,
        greedy_definition='immediate winning move, otherwise uniform random',
        **match_summary(records,seed=seed),games=records)
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report
