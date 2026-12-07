"""Full-game, both-color RL against a stationary opponent mixture and paired holdout evaluation."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import chess
import chess.engine
import torch
from hgnn_boardgame.replay_timing import summarize_move_decisions
from .actions import CLAIM_DRAW
from . import rules
from .config import TrainingConfig, PROJECT_ROOT, CHESS_ROOT
from .session import create_session
from .checkpoints import load_checkpoint, save_checkpoint
from .environment import ChessEnvironment
from .replay_rl import DiscreteSAC, snapshot, encode, distribution

OUT = CHESS_ROOT / 'rl_small'
BASELINE = CHESS_ROOT / 'baseline_small/supervised_best.pt'
# Frozen before training. No baseline puzzle/test positions are used for RL.
TRAIN_OPENINGS = [
    'e2e4 e7e5 g1f3 b8c6 f1c4 f8c5',
    'd2d4 d7d5 c2c4 e7e6 b1c3 g8f6',
    'e2e4 c7c5 g1f3 d7d6 d2d4 c5d4',
    'd2d4 g8f6 c2c4 g7g6 b1c3 f8g7',
    'e2e4 e7e6 d2d4 d7d5 b1c3 g8f6',
    'e2e4 c7c6 d2d4 d7d5 b1c3 d5e4',
]
VALIDATION_OPENINGS = ['g1f3 d7d5 g2g3 g8f6 f1g2 e7e6',
                       'b2b3 e7e5 c1b2 b8c6 e2e3 g8f6']
TEST_OPENINGS = ['c2c4 e7e5 b1c3 g8f6 g2g3 d7d5',
                 'd2d4 d7d5 c1f4 g8f6 e2e3 c7c5',
                 'e2e4 e7e5 b1c3 g8f6 f2f4 d7d5',
                 'g2g3 d7d5 f1g2 e7e5 d2d3 g8f6']


def write_json(path, value):
    temporary = Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


class OpponentPool:
    def __init__(self, baseline, config):
        self.baseline = baseline
        self.config = config
        self.engine = chess.engine.SimpleEngine.popen_uci(config.stockfish_path)
        self.settings = {'Threads': max(1, min(8, (os.cpu_count() or 2)-2)), 'Hash': 512,
                         'Skill Level': 20, 'UCI_LimitStrength': False}
        self.engine.configure(self.settings)
        self.metadata = {'id': dict(self.engine.id), 'options': self.settings,
                         'strong_seconds': .25, 'fast_seconds': .10,
                         'multipv': 1, 'tablebases': 'not downloaded (disk constraint)'}
        self.potential_cache = {}

    def close(self): self.engine.quit()

    def new_game(self): self.engine.configure({'Clear Hash': None})

    def move(self, board, rng, opponent, *, training=False):
        if opponent == 'mixture':
            # Independent draw on each opponent turn: stationary transition kernel for replay.
            opponent = rng.choices(['stockfish_strong','stockfish_fast','supervised'], [.5,.25,.25])[0]
        if opponent == 'supervised':
            action, probability = choose(self.baseline, board, self.config, None, training=training)
            return action, opponent
        if rules.DRAW_CLAIMS_ENABLED and not training and board.can_claim_draw():
            # Engine-side draw adjudication: claim only if continuation does not favor it.
            info = self.engine.analyse(board, chess.engine.Limit(time=.25))
            score = info['score'].pov(board.turn).score(mate_score=10000)
            if score <= 0: return CLAIM_DRAW, opponent
        result = self.engine.play(board, chess.engine.Limit(time=.25 if opponent=='stockfish_strong' else .1))
        return result.move.uci(), opponent

    def potential(self, board, agent_color):
        # A fixed state potential, not a per-step teacher-imitation target.
        key = board.fen()
        if key not in self.potential_cache:
            info = self.engine.analyse(board, chess.engine.Limit(nodes=3000))
            cp = info['score'].white().score(mate_score=10000)
            self.potential_cache[key] = .3 * math.tanh(cp/400)
        phi = self.potential_cache[key]
        return phi if agent_color else -phi


@torch.no_grad()
def choose(agent, board, config, generator, *, training=False):
    obs = snapshot(board)
    p, _, _, mask = distribution(agent, obs, config, training=training)
    if generator is None:
        index = p.argmax().item()
        probability = p[index].item()
    else:
        # Full-support exploration over the allowed candidate set; SAC permits off-policy replay.
        behavior = .95*p.cpu() + .05*mask.cpu().float()/mask.sum().item()
        index = torch.multinomial(behavior, 1, generator=generator).item()
        probability = behavior[index].item()
    return encode(obs)[3][index], probability


def play(agent, pool, opening, color, seed, training=False, opponent='mixture', gamma=.99):
    board = chess.Board()
    for move in opening.split(): board.push_uci(move)
    env = ChessEnvironment(board)
    board = env.board
    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed) if training else None
    pool.new_game()
    rows, moves, opponent_moves = [], [], []
    game_start_ply = len(board.move_stack)
    decision_times = []
    pending = None
    start = time.monotonic()
    # Intentionally no max_plies cutoff. Automatic 75-move/5-fold rules still apply.
    while env.outcome() is None:
        if board.turn == color:
            obs = snapshot(board)
            phi = pool.potential(board, color) if training else 0.
            if pending is not None:
                pending['next'] = obs
                pending['reward'] = gamma*phi - pending.pop('phi')
                rows.append(pending)
            decision_started = time.perf_counter()
            action, probability = choose(agent, board, pool.config, generator, training=training)
            decision_seconds = time.perf_counter() - decision_started
            if training:
                pending = dict(obs=obs, action=action, reward=0., next=None, done=False,
                               phi=phi, behavior_probability=probability, training_claims_allowed=False,
                               agent_color='white' if color else 'black', behavior_seed=seed,
                               game_start_ply=game_start_ply, decision_seconds=decision_seconds)
        else:
            decision_started = time.perf_counter()
            action, opponent_id = pool.move(board, rng, opponent, training=training)
            decision_seconds = time.perf_counter() - decision_started
            opponent_moves.append(opponent_id)
        if action == CLAIM_DRAW:
            env.step(CLAIM_DRAW, return_observation=False)
        else:
            env.step(chess.Move.from_uci(action), return_observation=False)
            moves.append(action)
            decision_times.append(decision_seconds)
        if len(moves) and len(moves) % 100 == 0:
            print(f'  game seed {seed}: {len(moves)} plies, continuing to a legal outcome', flush=True)
    outcome = env.outcome()
    reward = 0. if outcome.winner is None else (1. if outcome.winner == color else -1.)
    timing = summarize_move_decisions(decision_times)
    if training and pending is not None:
        pending['reward'] = reward - pending.pop('phi')  # terminal potential is exactly zero
        pending['done'] = True
        pending['next'] = None
        pending['game_timing'] = timing
        rows.append(pending)
    if training:
        pool.config.record_game_length(len(board.move_stack))
    return dict(environment_steps=len(moves),elapsed_seconds=time.monotonic()-start,color='white' if color else 'black', opening=opening, seed=seed,
                opponent=opponent, opponent_counts={x:opponent_moves.count(x) for x in set(opponent_moves)},
                result=outcome.result(), score=(reward+1)/2, reward=reward,
                termination=outcome.termination.name, plies=len(moves),
                total_plies=len(board.move_stack), claimed_draw=env.claimed_draw,
                moves=moves, final_fen=board.fen(), seconds=time.monotonic()-start, **timing), rows


def evaluate(agent, pool, openings, opponents, seed_base, label):
    games = []
    for oi, opening in enumerate(openings):
        for opponent in opponents:
            for color in (chess.WHITE, chess.BLACK):
                seed = seed_base+oi*10+int(color)
                game,_ = play(agent,pool,opening,color,seed,opponent=opponent)
                games.append(game)
                print(f'{label}: {len(games)} games; {opponent}, {game["color"]}, '
                      f'{game["result"]}, {game["plies"]} plies',flush=True)
    return dict(score=sum(x['score'] for x in games)/len(games), games=games)


def run(episodes=24, warm_replay=None, output=None, resume=None, test_openings_path=None):
    if episodes < 1:
        raise ValueError('episodes must be positive')
    if resume and (not warm_replay or not test_openings_path):
        raise ValueError('Continuation requires replay and a fresh, frozen test opening file')
    OUT = Path(output) if output else CHESS_ROOT / 'rl_small'
    test_openings = (json.loads(Path(test_openings_path).read_text(encoding='utf-8'))
                     if test_openings_path else TEST_OPENINGS)
    if not test_openings or len(set(test_openings)) != len(test_openings):
        raise ValueError('Test openings must be nonempty and unique')
    for opening in test_openings:
        if opening in TRAIN_OPENINGS + VALIDATION_OPENINGS or (resume and opening in TEST_OPENINGS):
            raise ValueError('Test opening was already used')
        board = chess.Board()
        for move in opening.split(): board.push_uci(move)
    OUT.mkdir(exist_ok=True)
    if (OUT/'protocol.json').exists():
        raise FileExistsError('Existing experiment: preserve results; use a new output directory for a new trial')
    torch.set_num_threads(2)
    torch.manual_seed(20261014)
    config = TrainingConfig(hidden_dim=64, checkpoint_dir=str(OUT))
    session = create_session(config)
    load_checkpoint(session, BASELINE)
    baseline = copy.deepcopy(session.agent).eval().requires_grad_(False)
    sac = DiscreteSAC(session)
    if warm_replay is not None:
        sac.buffer.load(warm_replay, require_no_claims=True)
    if resume is not None:
        sac.load(resume)
    starting_games = session.completed_games
    starting_updates = sac.updates
    pool = OpponentPool(baseline, config)
    protocol = dict(seed=20261014, episodes=episodes, baseline_sha256=hashlib.sha256(BASELINE.read_bytes()).hexdigest(),
                    engine=pool.metadata, train_openings=TRAIN_OPENINGS,
                    validation_openings=VALIDATION_OPENINGS, test_openings=test_openings,
                    resume=None if resume is None else str(resume),
                    resume_sha256=None if resume is None else hashlib.sha256(Path(resume).read_bytes()).hexdigest(),
                    starting_games=starting_games, starting_updates=starting_updates,
                    sac_training_initial=sac.training_state(),
                    update_budget_policy='requested updates plus cumulative actor floor after critic warmup',
                    training_mixture={'stockfish_strong':.5,'stockfish_fast':.25,'supervised':.25},
                    selection='highest paired validation game score vs frozen supervised; ties keep earlier checkpoint',
                    independent_test='four unseen opening lines, both colors, strongest Stockfish and frozen supervised',
                    algorithm='discrete SAC; twin Q, target networks, full legal-action expectation; frozen-prior KL .2',
                    gamma=.99, alpha=.02, potential='0.3*tanh(stockfish_white_cp/400) signed for agent; terminal potential 0',
                    warm_replay=None if warm_replay is None else str(warm_replay),
                    warm_replay_transitions=len(sac.buffer),
                    warm_replay_sha256=None if warm_replay is None else hashlib.sha256(Path(warm_replay).read_bytes()).hexdigest(),
                    replay_capacity=4096, updates_per_episode=24, training_ply_cutoff=None, training_claims_allowed=False)
    write_json(OUT/'protocol.json',protocol)
    training_log=[]
    validations=[]
    best_score=-1.
    best_state=None
    try:
        # Evaluate the unchanged reference on validation too; never select by test.
        reference_validation=evaluate(baseline,pool,VALIDATION_OPENINGS,['supervised'],30000,'validation baseline')
        write_json(OUT/'reference_validation.json',reference_validation)
        for episode in range(episodes):
            absolute_episode = starting_games + episode
            color = chess.WHITE if absolute_episode % 2 == 0 else chess.BLACK
            opening=TRAIN_OPENINGS[(absolute_episode//2)%len(TRAIN_OPENINGS)]
            game,rows=play(session.agent,pool,opening,color,1000+absolute_episode,training=True,gamma=sac.gamma)
            sac.record_collection(game)
            sac.buffer.add_episode(rows)
            metrics=None
            metrics=sac.train_updates(24)
            session.completed_games+=1
            training_log.append(dict(episode=episode+1,game=game,replay_size=len(sac.buffer),metrics=metrics))
            write_json(OUT/'training_log.json',training_log)
            sac.save(OUT/'resume_sac.pt')
            sac.buffer.save(OUT/'replay.json.gz')
            print(f'TRAIN {episode+1}/{episodes}: {game["color"]} {game["result"]}, '
                  f'{game["plies"]} plies; replay={len(sac.buffer)}; {metrics}',flush=True)
            if (episode+1)%8==0 or episode+1==episodes:
                val=evaluate(session.agent,pool,VALIDATION_OPENINGS,['supervised'],30000,'validation RL')
                validations.append(dict(episode=episode+1,**val))
                write_json(OUT/'validation.json',validations)
                if val['score']>best_score:
                    best_score=val['score']
                    best_state=copy.deepcopy(session.agent.state_dict())
                    session.optimizer=sac.actor_optimizer
                    save_checkpoint(session,OUT/'rl_best.pt')
        session.agent.load_state_dict(best_state)
        # Freeze model before either independent test evaluation. No updates or gate fitting afterwards.
        before=evaluate(baseline,pool,test_openings,['stockfish_strong','supervised'],50000,'TEST supervised')
        write_json(OUT/'test_supervised.json',before)
        after=evaluate(session.agent,pool,test_openings,['stockfish_strong','supervised'],50000,'TEST RL')
        write_json(OUT/'test_rl.json',after)
        deltas=[b['score']-a['score'] for a,b in zip(before['games'],after['games'])]
        groups=[sum(deltas[i:i+4])/4 for i in range(0,len(deltas),4)]
        rng=random.Random(100)
        boots=sorted(sum(rng.choices(groups,k=len(groups)))/len(groups) for _ in range(10000))
        result=dict(baseline_score=before['score'],rl_score=after['score'],
                    paired_delta=after['score']-before['score'],
                    opening_cluster_bootstrap_95=[boots[250],boots[9749]],
                    improved_point_estimate=after['score']>before['score'],
                    independent_evidence_positive=boots[250]>0,
                    baseline_validation=reference_validation['score'],best_rl_validation=best_score,
                    training_games=episodes,replay_size=len(sac.buffer),updates=sac.updates,
                    sac_training=sac.training_state(),
                    longest_game_plies=config.longest_game_plies,max_plies=config.max_plies)
        write_json(OUT/'results.json',result)
        print(json.dumps(result,indent=2),flush=True)
    finally:
        pool.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--episodes',type=int,default=24)
    parser.add_argument("--warm-replay", default=None)
    parser.add_argument('--output', default=None)
    parser.add_argument('--resume', default=None)
    parser.add_argument('--test-openings', default=None)
    args=parser.parse_args()
    run(args.episodes,args.warm_replay,args.output,args.resume,args.test_openings)
