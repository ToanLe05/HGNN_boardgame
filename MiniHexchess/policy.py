"""Device-aware legal-candidate policy for MiniHexchess."""
import math
import torch
from hgnn_boardgame.replay_choice import pick_replay_action
from .environment import MiniHexchessEnvironment

def forward(agent, observation):
    device = next(agent.parameters()).device
    return agent(observation['state'].to(device), observation['H'].to(device),
                 {k:v.to(device) for k,v in observation['candidates'].items()})

@torch.no_grad()
def select_hgnn_move(agent, board, temperature=1., *, return_probability=False, generator=None):
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError('Temperature must be finite and nonnegative')
    observation = MiniHexchessEnvironment(board).observe()
    if not observation['moves']: raise ValueError('Terminal position has no moves')
    logits, _ = forward(agent, observation)
    choice = pick_replay_action(logits, observation['moves'], temperature, generator)
    return choice if return_probability else choice[0]
