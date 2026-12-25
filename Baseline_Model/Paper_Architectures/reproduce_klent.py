"""Run the published KLENT trainer and play its trained policy in native Go."""

import ast
from difflib import unified_diff
import math
import os
from pathlib import Path
import shutil

from .reproduction_cli import PrerequisiteError, UnsupportedRules, digest, write_json
from .reproduction_scores import Player, milestones


BOARD_SIZE = 9
KOMI = 7.5
ALPHA = 0.03
BETA = 0.1
OPPONENT = "go_9x9_v0.ckpt"
OPPONENT_SHA256 = "c54820e3c1ac5bc0221ba48da6b6b977a5af4ae4ed035ab08e97c5f8d17e448c"
ARCHIVE = "klent-b10ff63d3d22.zip"
CODELOAD_SHA256 = "35e8d33fd83bbf0a3d45ef9dc995e1e75fad62b82e04efc0bfbbf14badcafcf2"


def author_training(run, source):
    opponent = run.args.aux or (
        run.root / "Baseline_Model" / "PGXGo9x9" / "checkpoints" / OPPONENT
    )
    if not opponent.is_file() or digest(opponent) != OPPONENT_SHA256:
        raise PrerequisiteError("Supply the released PGX Go 9x9 v0 opponent via --aux")
    baseline_dir = run.output / "baselines"
    baseline_dir.mkdir()
    shutil.copyfile(opponent, baseline_dir / OPPONENT)

    flags = ["env_id=go_9x9", f"seed={run.args.seed}", "wandb_on=false"]
    if run.smoke:
        flags += [
            "selfplay_vmap=4", "selfplay_step=192", "fitting_batch_size=32",
            "evaluation_vmap=2", "limit_simulator_evaluations=768",
        ]
        run.difference("The CPU smoke uses one training iteration of 768 simulated moves and two PGX evaluation games.")
    script = source / "main.py"
    if os.name == "nt":
        original = script.read_text(encoding="utf-8")
        if original.count("os.uname().nodename") != 1:
            raise RuntimeError("Unexpected upstream host metadata")
        script = run.output / "main_windows.py"
        patched = original.replace("import os\n", "import os\nimport platform\n", 1)
        patched = patched.replace("os.uname().nodename", "platform.node()")
        script.write_text(patched, encoding="utf-8")
        changes = unified_diff(original.splitlines(keepends=True), patched.splitlines(keepends=True),
                               fromfile="upstream/main.py", tofile="main_windows.py")
        (run.output / "windows-hostname.patch").write_text("".join(changes), encoding="utf-8")
        run.difference("Only the upstream host metadata uses platform.node() on Windows.")
    run.data.update(author_environment="pgx 2.5.0 go_9x9", author_overrides=flags,
                    evaluation_opponent={"file": str(opponent), "sha256": digest(opponent)})

    env = {
        "KERAS_BACKEND": "jax", "WANDB_MODE": "disabled",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    }
    if run.args.device == "cpu":
        env["JAX_PLATFORMS"] = "cpu"
    result = run.command("author_klent", [run.python, "-u", "-B", script, *flags],
                         cwd=run.output, python_paths=(source,), env_extra=env)
    checkpoint = run.output / "checkpoints" / f"go_9x9_{run.args.seed}" / "final.keras"
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise RuntimeError("KLENT finished without its final checkpoint")
    metrics = []
    for line in (run.output / result["log"]).read_text(encoding="utf-8").splitlines():
        if line.startswith("{'cost/"):
            metrics.append(ast.literal_eval(line))
    if not metrics:
        raise RuntimeError("KLENT did not record training and evaluation metrics")
    last = metrics[-1]
    wdl = {name: last["eval/vs_baseline_100/" + metric] for name, metric in (
        ("win", "win_rate"), ("draw", "draw_rate"), ("loss", "lose_rate")
    )}
    if not math.isfinite(last["train/total_loss"]) or not math.isclose(sum(wdl.values()), 1.0):
        raise RuntimeError("Non-finite training loss or incomplete evaluation")
    scheduled = 2 if run.smoke else 1024
    protocol = {"source": "author PGX evaluation", "paired_openings": False,
                "opponent_sha256": OPPONENT_SHA256,
                "actions": "one PGX environment step per lane; auto-reset replaces a terminal state in the same step"}
    saved = []
    for row in metrics:
        iteration = int(row["cost/iteration"])
        weights = checkpoint if row is last else checkpoint.with_name(f"{iteration:04d}.keras")
        rates = [row[f"eval/vs_baseline_100/{key}_rate"] for key in ("win", "draw", "lose")]
        wins, draws, losses = [round(rate * scheduled) for rate in rates]
        if wins + draws + losses != scheduled or any(not 0 <= rate <= 1 for rate in rates):
            raise RuntimeError("KLENT evaluation rates do not match the fixed PGX schedule")
        score = (wins + .5 * draws) / scheduled
        summary = dict(score=score, completed_score=score, wins=wins, draws=draws, losses=losses,
                       scheduled=scheduled, completed=scheduled, truncated=0, errors=0, illegal_moves=0)
        run.scores.record("pgx-author", "Go", {"size": BOARD_SIZE, "komi": KOMI},
                          progress=iteration, steps=int(row["cost/frames/total"]), protocol=protocol,
                          checkpoint=weights if weights.is_file() else None,
                          opponents={"PGX Go 9x9 v0": summary}, flush=False,
                          training={"samples_used": int(row["cost/frames/used"])})
        if weights.is_file():
            saved.append((iteration, int(row["cost/frames/total"]), weights))
    if run.scores.enabled:
        for index in sorted(milestones(len(saved) - 1)):
            iteration, actions, weights = saved[index]
            native_selfplay(run, score_checkpoint=weights, score_actions=actions, score_progress=iteration)
    return {
        "checkpoint": str(checkpoint), "sha256": digest(checkpoint),
        "iterations": last["cost/iteration"], "frames": last["cost/frames/total"],
        "frames_used": last["cost/frames/used"], "loss": last["train/total_loss"], "evaluation": wdl,
        "log": result["log"],
    }


def native_selfplay(run, *, score_checkpoint=None, score_actions=None, score_progress=0):
    checkpoint = score_checkpoint or run.args.checkpoint
    if checkpoint is None or not checkpoint.is_file():
        raise PrerequisiteError("Pass the trained KLENT final.keras as --checkpoint")
    os.environ["KERAS_BACKEND"] = "jax"
    if run.args.device == "cpu":
        os.environ.setdefault("JAX_PLATFORMS", "cpu")

    import jax
    import jax.numpy as jnp
    import keras
    import numpy as np
    from pgx._src.games.go import Game

    from Go.environment import GoEnvironment
    from Go.rules import Board, PASS, parse_point

    model = keras.models.load_model(checkpoint, compile=False, safe_mode=True)
    if tuple(model.input_shape[1:]) != (BOARD_SIZE, BOARD_SIZE, 17):
        raise UnsupportedRules("KLENT's Go bridge requires the trained PGX Go 9x9 input shape")
    game = Game(size=BOARD_SIZE, komi=KOMI)
    template = game.init()

    @jax.jit
    def policy(history, turn):
        obs = game.observe(template._replace(board_history=history), color=turn)
        prediction = model(obs[None].astype(jnp.float32), training=False)
        return (BETA * prediction["logits"][0] + prediction["qvalue"][0]) / (ALPHA + BETA + 1e-12)

    def action_index(move):
        if move == PASS:
            return BOARD_SIZE**2
        row, col = divmod(parse_point(move, BOARD_SIZE), BOARD_SIZE)
        return (BOARD_SIZE - 1 - row) * BOARD_SIZE + col

    if score_checkpoint is None:
        run.data.update(native_referee="GoEnvironment, Tromp–Taylor/positional superko",
                        checkpoint={"path": str(checkpoint), "sha256": digest(checkpoint)},
                        model_parameters=model.count_params())
        run.difference("The PGX encoder reads the eight native board snapshots with the PGX row order. Native legality and two-pass area scoring replace PGX's step, legality and 162-step termination.")
    def select(board, legal, history, rng):
        values = np.asarray(policy(history, np.int32(not board.turn)), dtype=np.float64)
        if values.shape != (BOARD_SIZE**2 + 1,) or not np.isfinite(values).all():
            raise RuntimeError("Invalid KLENT action scores")
        legal_values = values[[action_index(move) for move in legal]]
        probs = np.exp(legal_values - legal_values.max())
        return legal[rng.choice(len(legal), p=probs / probs.sum())]

    def update_history(history, board):
        history[1:] = history[:-1].copy()
        points = np.asarray(board.points, dtype=np.int32).reshape(BOARD_SIZE, BOARD_SIZE)
        history[0] = points[::-1].reshape(-1)

    def factory(seed):
        rng = np.random.default_rng(seed)
        position = GoEnvironment(Board(size=BOARD_SIZE, komi=KOMI))
        history = np.full((8, BOARD_SIZE**2), 2, dtype=np.int32)
        applied = 0

        def choose(board, moves, legal):
            nonlocal applied
            for move in moves[applied:]:
                position.step(move, return_observation=False)
                update_history(history, position.board)
                applied += 1
            return select(board, legal, history, rng)

        return Player(choose)

    if run.scores.enabled:
        panel = run.scores.native_panel("Go", {"size": BOARD_SIZE, "komi": KOMI})
        run.scores.native_point(panel, "pgx-trained-native-panel" if score_checkpoint else "native-fitted-policy",
                                factory, progress=score_progress, steps=score_actions, checkpoint=checkpoint,
                                inference="KLENT softmax on native legal moves")
    if score_checkpoint is not None:
        return
    run.scores.note("The native runner loads a fitted KLENT policy and performs no additional training.")
    report = {"games": [], "max_plies": 600, "komi": KOMI, "size": BOARD_SIZE}
    for seed in range(run.args.seed, run.args.seed + (run.args.limit or 2)):
        env = GoEnvironment(Board(size=BOARD_SIZE, komi=KOMI))
        rng = np.random.default_rng(seed)
        history = np.full((8, BOARD_SIZE**2), 2, dtype=np.int32)
        moves = []
        result = None
        for _ in range(report["max_plies"]):
            legal = list(env.board.legal_moves)
            move = select(env.board, legal, history, rng)
            _, result = env.step(move, return_observation=False)
            moves.append(move)
            update_history(history, env.board)
            if result is not None:
                break

        replay = GoEnvironment(Board(size=BOARD_SIZE, komi=KOMI))
        for move in moves:
            if move not in replay.board.legal_moves:
                raise RuntimeError("The project referee rejected a replayed Go move")
            replay.step(move, return_observation=False)
        if replay.outcome() != result:
            raise RuntimeError("Go score differs on replay")
        report["games"].append({
            "seed": seed, "status": "completed" if result else "truncated",
            "plies": len(moves), "moves": moves, "replayed_plies": len(moves),
            "result": result.result() if result else None,
            "termination": result.termination if result else None,
            "scores": [result.black_score, result.white_score] if result else None,
        })
        write_json(run.output / "selfplay.json", report)
        print(f"Go 9x9 seed {seed}: {report['games'][-1]['status']} after {len(moves)} plies", flush=True)
    if any(g["status"] != "completed" for g in report["games"]):
        raise RuntimeError("At least one native Go game reached the ply cap")
    return {"completed": len(report["games"]),
            "replayed_plies": sum(g["replayed_plies"] for g in report["games"])}


def reproduce(run):
    args = run.args
    if any(size not in (None, BOARD_SIZE) for size in (args.source_size, args.target_size)):
        raise UnsupportedRules("The selected public KLENT recipe plays Go 9x9")
    if run.mode == "original" and args.game not in (None, "Go", "go_9x9"):
        raise UnsupportedRules("Use the original public Go 9x9 recipe")
    allowed_stages = ("all", "train") if run.mode == "original" else ("all", "selfplay")
    if args.stage not in allowed_stages:
        raise PrerequisiteError(f"Supported stages are {', '.join(allowed_stages)}")
    if args.archive is None:
        bundled = Path(__file__).resolve().parent / "KLENT" / "upstream" / ARCHIVE
        if bundled.is_file():
            args.archive = bundled
    # Both archive containers were checked to contain the same 19 files at the pinned revision.
    if args.archive is None or digest(args.archive) == CODELOAD_SHA256:
        source = run.source(archive_hash=CODELOAD_SHA256, cache=run.cache / "klent-codeload")
    else:
        source = run.source()
    if args.command == "prepare":
        run.stage("pinned_source", lambda: {"path": str(source)})
    elif run.mode == "original":
        run.stage("author_pgx_train_and_evaluate", lambda: author_training(run, source))
    else:
        run.stage("native_go_selfplay", lambda: native_selfplay(run))

