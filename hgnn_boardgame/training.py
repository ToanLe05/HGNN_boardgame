"""Legacy on-policy update only. Old data must use replay_rl.DiscreteSAC."""
import math
import torch
import torch.nn.functional as F

def train_after_game(session, episode_memory, final_reward):
    """
    Huấn luyện HGNN dựa trên kết quả cuối ván.

    final_reward:
        +1.0: HGNN thắng
         0.0: Hòa
        -1.0: HGNN thua
    """
    if not episode_memory:
        print("Không có kinh nghiệm để huấn luyện.")
        return None

    if any(x.get("policy_version") != session.policy_version for x in episode_memory):
        raise ValueError("Stale or unversioned policy data: use DiscreteSAC replay, not REINFORCE")
    if any(not math.isfinite(x.get('temperature', 1.)) or x.get('temperature', 1.) <= 0
           for x in episode_memory):
        raise ValueError('On-policy training requires a finite temperature > 0')
    session.agent.train()

    policy_losses = []
    value_losses = []
    entropies = []

    device = next(session.agent.parameters()).device

    for experience in episode_memory:

        state = experience["state"].to(device)
        action = experience["action"]
        legal_actions = experience["legal_actions"]

        # Chạy lại Forward Pass CÓ gradient
        policy_logits, predicted_value = session.agent(
            state, experience["H"].to(device),
            {k: v.to(device) for k, v in experience["candidates"].items()}
        )

        # Chỉ xét logits hợp lệ
        valid_logits = policy_logits / experience.get('temperature', 1.)
        if "policy_mask" in experience:
            valid_logits = valid_logits.masked_fill(~experience["policy_mask"].to(device), -1e9)

        log_probs = F.log_softmax(valid_logits, dim=0)
        probs = log_probs.exp()

        # Tìm vị trí hành động đã chọn
        local_action_idx = legal_actions.index(action)

        selected_log_prob = log_probs[local_action_idx]

        # Reward của ván đấu
        target_value = torch.tensor(
            final_reward,
            dtype=predicted_value.dtype,
            device=device
        )

        predicted_value = predicted_value.squeeze()

        # Advantage, không truyền gradient qua baseline
        advantage = (
            target_value - predicted_value.detach()
        )

        # REINFORCE with baseline
        policy_loss = -selected_log_prob * advantage

        # Value regression
        value_loss = F.mse_loss(
            predicted_value,
            target_value
        )

        # Entropy để duy trì khám phá
        entropy = -(probs * log_probs).sum()

        policy_losses.append(policy_loss)
        value_losses.append(value_loss)
        entropies.append(entropy)

    mean_policy_loss = torch.stack(policy_losses).mean()
    mean_value_loss = torch.stack(value_losses).mean()
    mean_entropy = torch.stack(entropies).mean()

    total_loss = (
        mean_policy_loss
        + 0.5 * mean_value_loss
        - 0.01 * mean_entropy
    )

    session.optimizer.zero_grad()
    total_loss.backward()

    # Tránh gradient bùng nổ
    torch.nn.utils.clip_grad_norm_(
        session.agent.parameters(),
        max_norm=1.0
    )

    session.optimizer.step()
    session.policy_version += 1
    session.agent.eval()

    metrics = {
        "total_loss": total_loss.item(),
        "policy_loss": mean_policy_loss.item(),
        "value_loss": mean_value_loss.item(),
        "entropy": mean_entropy.item(),
        "reward": final_reward
    }

    print("\n=== TRAINING ===")
    print(f"Reward       : {final_reward:+.1f}")
    print(f"Policy Loss  : {metrics['policy_loss']:.4f}")
    print(f"Value Loss   : {metrics['value_loss']:.4f}")
    print(f"Entropy      : {metrics['entropy']:.4f}")
    print(f"Total Loss   : {metrics['total_loss']:.4f}")

    return metrics
