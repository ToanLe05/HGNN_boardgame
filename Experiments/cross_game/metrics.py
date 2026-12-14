"""Learning curves and explicitly paired contrasts for the research questions."""

from collections import defaultdict
from math import isfinite
from statistics import fmean
import random

from .protocol import Arm, ENCODERS, METHODS, HYBRIDS


def panel_outcomes(opponents):
    """Pool completed matches for win rate, keeping capped games visible."""
    counts = {key: sum(row[key] for row in opponents.values())
              for key in ("wins", "draws", "losses", "capped")}
    completed = counts["wins"] + counts["draws"] + counts["losses"]
    return {**counts, "completed_matches": completed, "matches": completed + counts["capped"],
            "win_rate_completed": counts["wins"] / completed if completed else None}


def curve(points, threshold, *, budget=None, expected_steps=None):
    steps = [point["step"] for point in points]
    budget = (steps[-1] if steps else 0) if budget is None else budget
    if any(not 0 <= step <= budget for step in steps) or steps != sorted(set(steps)):
        raise ValueError("Curve checkpoints must be strictly increasing and within the adaptation budget")
    expected = list(expected_steps) if expected_steps is not None else (steps or [0])
    if (not expected or expected[0] != 0 or expected[-1] != budget or expected != sorted(set(expected))
            or not set(steps) <= set(expected)):
        if expected_steps is not None:
            raise ValueError("Curve checkpoints do not match the planned milestones")
        expected = sorted(set(steps) | {0, budget})
    by_step = {point["step"]: (point.get("evaluation") or {}).get("score") for point in points}
    scores = [by_step.get(step) for step in expected]
    if any(score is not None and (not isfinite(score) or not 0 <= score <= 1) for score in scores):
        raise ValueError("Curve scores must be between zero and one")
    crossing = next((step for step, score in zip(expected, scores, strict=True)
                     if score is not None and score >= threshold), None)
    missing = scores.count(None)
    area = None if missing or not budget else sum(
        (right - left) * (a + b) / 2
        for left, right, a, b in zip(expected[:-1], expected[1:], scores[:-1], scores[1:], strict=True))
    censored = budget if crossing is None and not missing and budget else None
    return {"zero_shot": by_step.get(0), "final_score": by_step.get(budget),
            "auc": area, "nauc": area / budget if area is not None else None,
            "steps_to_threshold": crossing, "right_censored_at": censored,
            "threshold_status": ("reached" if crossing is not None else
                                 "right_censored" if censored is not None else "incomplete"),
            "missing_scores": missing}


def interval(values, repetitions, seed=1729):
    if not values:
        return {"mean": None, "ci95": None, "paired_seeds": 0}
    estimate = fmean(values)
    if len(values) < 2:
        return {"mean": estimate, "ci95": None, "paired_seeds": len(values)}
    randomizer = random.Random(seed)
    samples = sorted(fmean(randomizer.choices(values, k=len(values))) for _ in range(repetitions))
    def quantile(prob):
        location = (len(samples) - 1) * prob
        index = int(location)
        return samples[index] + (location - index) * (samples[min(index + 1, len(samples) - 1)] - samples[index])
    return {"mean": estimate, "ci95": [quantile(.025), quantile(.975)], "paired_seeds": len(values)}


def contrast_terms(profile, question, target, chosen):
    def gain(encoder, method):
        return {Arm(encoder, method, "transfer"): 1, Arm(encoder, method, "scratch"): -1}

    def delta(a, b):
        return a | {arm: -value for arm, value in b.items()}

    def transfer(encoder, method):
        return {Arm(encoder, method, "transfer"): 1}

    if question == "p1":
        local = gain("gnn", "sac") if profile == "v1" else gain("hgnn", "sac_esp")
        result = {"transfer_gain": local}
        if profile == "table" and target in ("hex9", "hex11"):
            baseline = gain("soemers_hex", "alphazero")
            result["soemers_transfer_gain"] = baseline
            result["transfer_gain_minus_soemers"] = delta(local, baseline)
            result["transferred_actor_minus_soemers"] = delta(
                transfer("hgnn", "sac_esp"), transfer("soemers_hex", "alphazero"))
        return result
    if question == "p2":
        method = "sac" if profile == "v1" else "sac_esp"
        gnn, hgnn = (gain(encoder, method) for encoder in ENCODERS)
        return {"gnn_transfer_gain": gnn, "hgnn_transfer_gain": hgnn,
                "hgnn_minus_gnn_transfer_gain": delta(hgnn, gnn)}
    if question == "p3":
        if profile == "v1":
            rl, whole, esp = (transfer(chosen, method) for method in METHODS)
        else:
            rl, whole, esp = (gain("hgnn", method) for method in HYBRIDS)
        return {"esp_minus_sac": delta(esp, rl), "esp_minus_global": delta(esp, whole)}
    if question == "factorial":
        method = "esp" if profile == "v1" else "sac_esp"
        return {"representation_by_method": delta(
            delta(transfer("hgnn", method), transfer("hgnn", "sac")),
            delta(transfer("gnn", method), transfer("gnn", "sac")),
        )}
    raise ValueError(question)


def summarize(profile, question, reports, targets, seeds, specs, settings, chosen):
    contrast_values = defaultdict(lambda: defaultdict(dict))
    by_arm = {}
    for target in targets:
        for name, terms in contrast_terms(profile, question, target, chosen).items():
            metrics = ("nauc", "final_score", "zero_shot", "heldout_final_score")
            for metric in metrics:
                contrast_values[name, metric][target] = {}
            for seed in seeds:
                jobs = [reports[target, seed, arm] for arm in terms]
                for metric in metrics:
                    values = [(entry.get("final_test") or {}).get("evaluation", {}).get("score")
                              if metric == "heldout_final_score" else entry["curve"][metric] for entry in jobs]
                    if None not in values:
                        contrast_values[name, metric][target][seed] = sum(
                            value * weight for value, weight in zip(values, terms.values(), strict=True))

    for (target, seed, arm), report in reports.items():
        if target in targets and seed in seeds:
            by_arm.setdefault(target, {}).setdefault(arm.key, []).append(report["curve"])
    reach = {
        target: {arm: {"fraction_reached": sum(row["steps_to_threshold"] is not None for row in curves) / len(curves),
                       "right_censored": sum(row["right_censored_at"] is not None for row in curves),
                       "runs_with_missing_scores": sum(row["missing_scores"] > 0 for row in curves)}
                 for arm, curves in arms.items()}
        for target, arms in by_arm.items()
    }
    result = {}
    for (name, metric), games in contrast_values.items():
        tiers = defaultdict(list)
        for game in games:
            tiers[specs[game]["tier"]].append(game)

        def paired(game_ids):
            complete = [seed for seed in seeds if all(seed in games[game] for game in game_ids)]
            return [fmean(games[game][seed] for game in game_ids) for seed in complete]

        complete = [seed for seed in seeds if all(seed in by_seed for by_seed in games.values())]
        values = [fmean(fmean(games[g][seed] for g in group) for group in tiers.values()) for seed in complete]
        result.setdefault(name, {})[metric] = {
            "games": {game: {**interval(list(by_seed.values()), settings.bootstrap_repetitions),
                             "pair_deltas": by_seed} for game, by_seed in games.items()},
            "tiers": {tier: interval(paired(group), settings.bootstrap_repetitions)
                      for tier, group in tiers.items()},
            "equal_tier_weight": interval(values, settings.bootstrap_repetitions),
        }
    return {"contrasts": result, "threshold": reach}


def select_representation(reports, targets, seeds, specs):
    means = {}
    for encoder in ENCODERS:
        tiers = defaultdict(list)
        for target in targets:
            scores = [reports[target, seed, Arm(encoder, "sac", "transfer")]["curve"]["nauc"] for seed in seeds]
            if None in scores:
                raise RuntimeError("P2 selection requires nAUC on the entire planned validation grid")
            tiers[specs[target]["tier"]].append(fmean(scores))
        means[encoder] = fmean(fmean(scores) for scores in tiers.values())
    return {"chosen": max(ENCODERS, key=means.get), "nauc_by_representation": means,
            "validation_targets": targets, "validation_seeds": list(seeds)}
