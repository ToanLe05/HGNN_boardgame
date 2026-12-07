"""Self-play rollout and complete-game replay, with explicit truncation."""
import argparse
import time
import json
from pathlib import Path

import torch
from hgnn_boardgame.replay_timing import summarize_move_decisions
from .rules import Board
from .policy import select_hgnn_move


def play_game(player1_agent, player2_agent, *, board=None, temperature=1., max_plies=1000, seed=None):
    started=time.perf_counter()
    if max_plies < 1:
        raise ValueError('max_plies must be positive')
    board = Board() if board is None else board.copy()
    if seed is None:
        seed = int(torch.randint(0, 2**31, ()).item())
    generator = torch.Generator().manual_seed(seed)
    game_start_ply = len(board.moves)
    trajectories = {True: [], False: []}
    played = []
    decision_times = []
    for _ in range(max_plies):
        if board.outcome() is not None:
            break
        color = board.turn
        decision_started = time.perf_counter()
        choice = select_hgnn_move(player1_agent if color else player2_agent, board, temperature,
                                  return_probability=True, generator=generator)
        decision_seconds = time.perf_counter() - decision_started
        # Custom policies can return only a move; its sampling probability is unknown.
        move, probability = choice if isinstance(choice, tuple) else (choice, None)
        trajectories[color].append(dict(obs=board.snapshot(), action=move,
            behavior_probability=probability, behavior_seed=seed,
            behavior_temperature=temperature, game_start_ply=game_start_ply,
            decision_seconds=decision_seconds))
        board.push(move)
        played.append(move)
        decision_times.append(decision_seconds)
    outcome = board.outcome()
    timing = summarize_move_decisions(decision_times)
    rows = []
    if outcome is not None:
        for color, steps in trajectories.items():
            for i, step in enumerate(steps):
                done = i == len(steps)-1
                reward = (0 if outcome.winner is None else 1 if outcome.winner == color else -1) if done else 0
                rows.append(dict(**step, next=None if done else steps[i+1]['obs'],
                    reward=reward, done=done, perspective='same_player_turns',
                    terminal=board.snapshot() if done else None,
                    game_timing=timing if done else None))
    return dict(environment_steps=len(played),elapsed_seconds=time.perf_counter()-started,finished=outcome is not None, truncated=outcome is None,
                result=None if outcome is None else outcome.result(),
                winner=None if outcome is None else outcome.winner,
                score=None if outcome is None else dict(black=outcome.black_score,white=outcome.white_score,margin=outcome.black_score-outcome.white_score),
                termination=None if outcome is None else outcome.termination,
                moves=played, final=board.snapshot(), rows=rows, **timing)


def main():
    from .checkpoints import session_from_checkpoint, save_checkpoint
    from .session import create_session
    from .replay_rl import DiscreteSAC
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint')
    parser.add_argument('--resume', help='Full SAC checkpoint; replay.gz loaded from output if present')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'self_play_run')
    parser.add_argument('--games', type=int, default=10)
    parser.add_argument('--max-plies', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--train', action='store_true')
    args = parser.parse_args()
    if args.games < 1 or args.max_plies < 1:
        parser.error('games/max-plies must be positive')
    if args.resume and args.checkpoint:
        parser.error('choose --resume or --checkpoint')
    import torch
    torch.manual_seed(args.seed)
    if args.resume:
        learner = DiscreteSAC.from_checkpoint(args.resume)
        session = learner.session
        replay = args.output/'replay.gz'
        if replay.exists(): learner.buffer.load(replay)
    else:
        session = session_from_checkpoint(args.checkpoint) if args.checkpoint else create_session()
        learner = DiscreteSAC(session, seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    for _ in range(args.games):
        game = play_game(session.agent, session.agent, max_plies=args.max_plies)
        learner.record_collection(game)
        if game['finished'] and game['rows']:
            learner.buffer.add_episode(game['rows'])
            if args.train:
                game['training'] = learner.train_updates(max(1,len(game['rows'])//16))
                session.completed_games += 1
        reports.append({k:v for k,v in game.items() if k != 'rows'})
        print(f"game {len(reports)}: {game['result'] or 'truncated'} ({len(game['moves'])} plies)")
    (args.output/'games.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
    if args.train:
        learner.save(args.output/'sac.pt')
        learner.buffer.save(args.output/'replay.gz')
        save_checkpoint(session, args.output/'actor.pt')


if __name__ == '__main__':
    main()
