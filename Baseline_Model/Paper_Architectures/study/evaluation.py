"""Action-indexed metrics for the baseline transfer study."""

from ..reproduction_panel import CANDIDATE, Evaluator, Node, Policy, UCT
from ..reproduction_scores import normalized_auc


def curves(snapshots, threshold):
    result = {}
    for opponent in snapshots[0]["opponents"]:
        scores = [p["opponents"][opponent]["score"] for p in snapshots]
        episodes = [p["progress"] for p in snapshots]
        steps = [p["training"]["environment_steps"] for p in snapshots]

        crossing = next((i for i, value in enumerate(scores) if value is not None and value >= threshold), None)
        result[opponent] = dict(zero_shot=scores[0], final=scores[-1], nAUC_episodes=normalized_auc(episodes, scores),
                                nAUC_actions=normalized_auc(steps, scores), threshold=threshold,
                                first_threshold_episodes=episodes[crossing] if crossing is not None else None,
                                first_threshold_actions=steps[crossing] if crossing is not None else None,
                                complete=all(x is not None for x in scores),
                                threshold_status=("reached" if crossing is not None else
                                                  "right_censored" if all(x is not None for x in scores) else "incomplete"))
    return result
