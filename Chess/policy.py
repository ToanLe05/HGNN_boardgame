"""Score only supplied legal candidates, preserving their order for replay."""
import math
import torch
from . import rules
from .actions import move_to_action, encode_candidates, CLAIM_DRAW, CLAIM_DRAW_ACTION
from .encoding import board_to_tensor
from .hypergraphs import create_chess_hyperedges


def select_hgnn_move(session, board, valid_moves, temperature=1.0, *, training=False):
    if not math.isfinite(temperature) or temperature < 0 or (training and temperature == 0):
        raise ValueError('Temperature must be finite and nonnegative; on-policy training requires temperature > 0')
    if board.is_game_over(claim_draw=False):
        raise ValueError("Game has ended")
    unique = {item["chess_move"].uci(): item for item in valid_moves}
    candidates = list(unique.values())
    if rules.DRAW_CLAIMS_ENABLED and board.can_claim_draw():
        candidates.append({"chess_move": CLAIM_DRAW, "uci": CLAIM_DRAW, "kind": CLAIM_DRAW})
    if not candidates:
        raise ValueError("No valid moves to select")
    device = next(session.agent.parameters()).device
    state = board_to_tensor(board)
    H = create_chess_hyperedges(board)
    encoded = encode_candidates(board, [item["chess_move"] for item in candidates])
    session.agent.eval()
    with torch.no_grad():
        logits, value = session.agent(state.to(device), H.to(device),
                                      {k: v.to(device) for k, v in encoded.items()})
    policy_mask = claim_policy_mask(logits, value, encoded, session.config, training=training)
    logits = logits.masked_fill(~policy_mask.to(device), -1e9)
    probabilities = torch.softmax(logits / temperature if temperature > 0 else logits, dim=0)
    index = (torch.multinomial(probabilities, 1).item() if temperature > 0
             else logits.argmax().item())
    actions = [CLAIM_DRAW_ACTION if item["chess_move"] == CLAIM_DRAW
               else move_to_action(item["chess_move"]) for item in candidates]
    return {"move": candidates[index], "state": state, "H": H, "candidates": encoded,
            "action": actions[index], "legal_actions": actions, "action_index": index,
            "probability": probabilities[index].item(), "value": value.item(),
            "policy_mask": policy_mask.cpu(), "policy_version": session.policy_version,
            "temperature": temperature}


def claim_policy_mask(logits, value, candidates, config, *, training=False):
    """Conservative learned-score gate, applied before temperature/exploration.

    Claim confidence is the raw policy softmax mass, not a calibrated win probability.
    Store this rollout mask so policy-gradient replay uses the same distribution.
    """
    mask = torch.ones_like(logits, dtype=torch.bool)
    claims = candidates["features"][:, 12].to(logits.device).bool()
    if training or not rules.DRAW_CLAIMS_ENABLED:
        mask[claims] = False
        return mask
    if claims.any():
        probability = torch.softmax(logits, dim=0)
        mask[claims] = ((probability[claims] >= config.claim_min_probability) &
                        (value.item() <= config.claim_max_value))
    return mask
