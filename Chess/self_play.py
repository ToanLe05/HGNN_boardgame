"""Two SAC learners playing frozen copies of one another, without an engine.

Opponents stay fixed throughout each collection/update round. Replay is cleared
when the opponent changes, avoiding stale transitions from a different opponent
kernel. Both players learn in both colors; only legally completed games commit.
"""
import argparse
import copy
from pathlib import Path
import chess
import torch
from .config import TrainingConfig
from .session import create_session
from .checkpoints import load_checkpoint, save_checkpoint
from .replay_rl import DiscreteSAC
from .rl_experiment import choose, play, write_json
from . import rules
from .control import game_control, accumulate_control


class FrozenAgentOpponent:
    def __init__(self, agent, config):
        self.agent = copy.deepcopy(agent).eval().requires_grad_(False)
        self.config = config

    def new_game(self):
        pass

    def potential(self, board, color):
        return 0.  # Genuine outcome rewards; no engine or puzzle teacher.

    def move(self, board, rng, opponent, *, training=False):
        generator = torch.Generator().manual_seed(rng.randrange(2**31)) if training else None
        action, _ = choose(self.agent, board, self.config, generator, training=training)
        return action, 'frozen_agent'


def train_round(learners, games_per_agent=2, updates=64, seed=0, opening=''):
    if len(learners) != 2 or games_per_agent < 2 or games_per_agent % 2 or updates < 1:
        raise ValueError('Two learners, an even number of games >= 2 and positive updates required')
    opponents = [FrozenAgentOpponent(x.actor, x.session.config) for x in learners]
    logs = []
    for learner in learners:
        learner.buffer.rows.clear()
    for i, learner in enumerate(learners):
        pool = opponents[1-i]
        for game_index in range(games_per_agent):
            color = chess.WHITE if game_index % 2 == 0 else chess.BLACK
            game, rows = play(learner.actor, pool, opening, color,
                              seed + i * games_per_agent + game_index,
                              training=True, opponent='frozen_agent', gamma=learner.gamma)
            learner.record_collection(game)
            learner.buffer.add_episode(rows)
            learner.session.completed_games += 1
            game['control'] = game_control(game)
            accumulate_control(learner.session.control_statistics, game['control'], game['color'])
            logs.append(dict(learner=i, game=game, transitions=len(rows)))
    # No learner changes while either side is still collecting this round.
    metrics = []
    for learner in learners:
        result = None
        result = learner.train_updates(updates)
        metrics.append(result)
    return dict(games=logs, metrics=metrics,
                replay_sizes=[len(x.buffer) for x in learners])


def run(checkpoint, output, rounds=1, games_per_agent=2, updates=64, seed=20261106):
    if rounds < 1 or games_per_agent < 2 or games_per_agent % 2 or updates < 1:
        raise ValueError('Positive rounds/updates and even games-per-agent >= 2 required')
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'protocol.json').exists():
        raise FileExistsError('Use a new output directory')
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    learners = []
    for i in range(2):
        session = create_session(TrainingConfig(hidden_dim=64, checkpoint_dir=str(out)))
        load_checkpoint(session, checkpoint)
        learners.append(DiscreteSAC(session, seed=seed+i))
    write_json(out/'protocol.json', dict(checkpoint=str(checkpoint), rounds=rounds,
               games_per_agent=games_per_agent, updates_per_round=updates, seed=seed,
               sac_training_initial=learners[0].training_state(),
               update_budget_policy='requested updates plus cumulative actor floor after critic warmup',
               representation=rules.REPRESENTATION_VERSION, draw_claims_enabled=False,
               opponent='other learner frozen at round start',
               replay='cleared at each opponent refresh; reused within fixed-opponent round'))
    logs = []
    for index in range(rounds):
        result = train_round(learners, games_per_agent, updates,
                             seed+index*2*games_per_agent)
        logs.append(dict(round=index+1, **result))
        write_json(out/'training_log.json', logs)
        for i, learner in enumerate(learners):
            save_checkpoint(learner.session, out/f'agent_{i}.pt')
            learner.save(out/f'learner_{i}.pt')
            learner.buffer.save(out/f'replay_{i}.json.gz')
            write_json(out/f'agent_{i}_summary.json', dict(
                network_config=learner.session.config.network_config(),
                use_evolved_topology=learner.actor.hgnn1.use_evolved_topology,
                control_statistics=learner.session.control_statistics))
        print(f'Self-play round {index+1}/{rounds}: {result["replay_sizes"]}', flush=True)
    return logs


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--games-per-agent', type=int, default=2)
    parser.add_argument('--updates', type=int, default=64)
    args = parser.parse_args()
    run(args.checkpoint, args.output, args.rounds, args.games_per_agent, args.updates)
