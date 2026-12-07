"""Legal-candidate HGNN selection, value from side-to-move perspective."""
import math
import torch
from hgnn_boardgame.replay_choice import pick_replay_action
from .environment import WatermelonChessEnvironment


def forward(agent, observation):
    device = next(agent.parameters()).device
    return agent(observation['state'].to(device), observation['H'].to(device),
                 {k: v.to(device) for k,v in observation['candidates'].items()})


@torch.no_grad()
def select_hgnn_move(agent, board, temperature=1.0, *, return_probability=False, generator=None):
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError('Temperature must be finite and nonnegative')
    obs = WatermelonChessEnvironment(board).observe()
    if not obs['moves']:
        return None
    agent.eval()
    logits, _ = forward(agent, obs)
    choice = pick_replay_action(logits, obs['moves'], temperature, generator)
    return choice if return_probability else choice[0]
