"""Polygames native reproduction and native Hex feature bridge."""

from dataclasses import replace
from pathlib import Path
import json
import random
import re

from .reproduction_cli import PrerequisiteError, UnsupportedRules, digest, download, write_json
from .reproduction_scores import Player


class NativeHex:
    def __init__(self, oracle, size):
        self.oracle = oracle
        self.game, self.Context = oracle.game, oracle.Context
        self.size = size
        self.id = f"hex{size}"
        self.spec = {"family": "Hex"}

    def start(self):
        from Hex.environment import HexEnvironment
        from Hex.rules import Board

        pos = NativePosition(self, HexEnvironment(Board(size=self.size, swap=True)), self.oracle.start())
        self.oracle.assert_position(pos.env.board, pos.context)
        return pos


class NativePosition:
    def __init__(self, model, env, context, steps=0):
        self.model, self.env, self.context, self.steps = model, env, context, steps
        self._actions = None

    @property
    def seat(self):
        return self.env.board.player

    @property
    def terminal(self):
        return self.env.outcome() is not None

    @property
    def winner(self):
        outcome = self.env.outcome()
        if outcome is None:
            raise ValueError("No winner in a nonterminal state")
        return 1 if outcome.winner is True else 2 if outcome.winner is False else 0

    def raw_moves(self):
        if self._actions is None:
            self._actions = self.model.oracle.moves(self.context) if not self.terminal else {}
            if set(self._actions) != set(self.env.board.legal_moves):
                raise ValueError("Ludii tensor view disagrees with native legal moves")
        return tuple(self._actions.values())

    def copy(self):
        return type(self)(self.model, type(self.env)(self.env.board),
                          self.model.Context(self.context), self.steps)

    def apply(self, move):
        if self._actions is None:
            self.raw_moves()
        matching = [name for name, candidate in self._actions.items() if candidate.equals(move)]
        if len(matching) != 1:
            raise ValueError("Could not map a Polygames action into the native Hex position")
        self.env.step(matching[0], return_observation=False)
        self.model.game.apply(self.context, self._actions[matching[0]])
        self.model.oracle.assert_position(self.env.board, self.context)
        self.steps += 1
        self._actions = None


def original_probe(run, jar, sizes):
    import jpype
    from hgnn_boardgame.java_runtime import ensure_jvm

    path = next((file for file in (run.root / "tools" / "java").glob("*/bin/server/jvm.dll")), None)
    ensure_jvm(jar, work=run.output / "java", jvm=path)
    wrapper = jpype.JClass("utils.LudiiGameWrapper")
    state = jpype.JClass("utils.LudiiStateWrapper")
    array = jpype.JArray(jpype.JString)
    boards = []
    for n in sizes:
        options = array([f"Board Size/{n}x{n}", "Swap Rules/On", "End Rules/Standard"])
        game = wrapper.construct("Hex.lud", options)
        trial = state(game)
        if trial.numLegalMoves() != n * n:
            raise RuntimeError("Original Ludii did not load the requested Hex size")
        boards.append(game)
    a, b = boards
    root = state(a)
    initial = root.numLegalMoves()
    root.applyNthMove(0)
    next_count, next_player = root.numLegalMoves(), root.currentPlayer()
    plies = 1
    while not root.isTerminal():
        root.applyNthMove(0)
        plies += 1
    returns = list(map(float, root.returns()))
    return {"jar_sha256": digest(jar), "sizes": list(sizes), "legal_moves_initial": initial,
            "legal_moves_after_one": next_count, "current_player_after_one": next_player,
            "plies_to_terminal": plies, "terminal_returns": returns,
            "state_channels": list(map(int, b.stateTensorSourceChannels(a))),
            "move_channels": list(map(int, b.moveTensorSourceChannels(a)))}


def author_evaluation_summary(log, games):
    records = re.findall(r"^@@@eval: win: ([0-9.]+), tie: ([0-9.]+), loss: ([0-9.]+), avg: [0-9.]+$",
                         Path(log).read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
    if len(records) != 1:
        raise ValueError(f"Expected one Polygames match summary in {log}")
    percentages = [float(value) for value in records[0]]
    wins, draws, losses = [round(value * games / 100) for value in percentages]
    if (wins + draws + losses != games
            or any(abs(count * 100 / games - value) > .0051
                   for count, value in zip((wins, draws, losses), percentages, strict=True))):
        raise ValueError(f"Polygames percentages do not match the requested game count in {log}")
    score = (wins + .5 * draws) / games
    return dict(wins=wins, draws=draws, losses=losses, scheduled=games, completed=games,
                score=score, completed_score=score, truncated=None)


def original(run, sizes):
    from Baseline_Model.Polygames_Transfer_Reproduction import reproduce as author

    if run.scores is not None:
        run.scores.note("The author C++/JNI run exposes wall-clock budgets and saved models; it has no measured action-indexed fixed-opponent data in this wrapper.")

    args = run.args
    if args.stage not in ("all", "probe", "build"):
        raise PrerequisiteError("Use --stage all, probe or build")
    jar = download(author.LUDII, run.cache / "Ludii-1.1.6.jar", checksum=author.LUDII_SHA256)
    if args.stage == "probe":
        run.difference("Java rules and channel mapping were checked, without the original C++ self-play trainer.")
        run.stage("author_ludii_channel_and_step_probe", lambda: original_probe(run, jar, sizes))
        return

    def check_repo():
        folder = args.checkout
        if folder is None:
            if args.command == "prepare":
                return author.prepare(run.cache / "polygames_native", ludii_jar=jar)
            raise PrerequisiteError("A built pinned Polygames checkout is required via --checkout")
        return author.check_checkout(folder)

    run.difference("The public scripts do not identify the complete historical Polygames build; the runner logs its exact pinned revision.")
    if run.smoke:
        run.difference("Local CPU budget uses the author's smoke_budget instead of eight GPUs and 20 hours.")
    folder = Path(run.stage("pinned_native_checkout", lambda: str(check_repo())))
    if args.stage == "build":
        run.stage("cxx_jni_build", lambda: str(author.build(folder, python=run.python)))
    elif args.command == "run":
        options = [author.Game("LudiiHex.lud", (f"Board Size/{size}x{size}",)) for size in sizes]
        if args.config is not None:
            data = json.loads(args.config.read_text(encoding="utf-8"))
            options = [author.Game(data[key]["name"], tuple(data[key].get("options", ())))
                       for key in ("source", "target")]
            run.data["pair_config"] = {"sha256": digest(args.config), "domains": data}
        a, b = options
        defaults = author.smoke_budget(device=args.device) if run.smoke else author.Budget()
        budget = replace(defaults, seed=args.seed)
        report = run.stage("polygames_original_transfer", lambda: author.transfer_experiment(
            folder, a, b, run.output / "experiment", budget=budget, python=run.python,
            java=run.java, javac=args.javac, compiler_jar=args.ecj,
            run_40h_control=not run.smoke, auto_tune_fine=args.case != "fixed-width",
        ))
        artifacts = report["outcomes"]
        protocol = {"source": "author pypolygames eval aggregates", "rollouts": budget.evaluation_rollouts,
                    "board": report["target"], "per_game_status_available": False,
                    "opponent_checkpoint": artifacts["target_scratch"]}
        for progress, (artifact, evaluation) in enumerate((("zero_shot", "zero_eval"), ("fine_tuned", "fine_eval"))):
            result = author_evaluation_summary(artifacts[evaluation], budget.evaluation_games)
            run.scores.record("author-vs-scratch", b.name, report["target"], progress=progress,
                              steps=0 if progress == 0 else None, checkpoint=artifacts[artifact],
                              protocol=protocol, opponents={"Trained scratch": result})
        if "fine_double_eval" in artifacts:
            result = author_evaluation_summary(artifacts["fine_double_eval"], budget.evaluation_games)
            run.scores.record("author-vs-double-budget", b.name, report["target"], progress=1,
                              steps=None, checkpoint=artifacts["fine_tuned"],
                              protocol={**protocol, "opponent_checkpoint": artifacts["target_double_budget"]},
                              opponents={"Double-budget scratch": result})
        if run.scores.enabled:
            run.scores.note("The author C++ comparison uses its frozen scratch checkpoints. The named roster is available in project mode.")


def project(run, sizes):
    import torch
    from Hex.ludii_oracle import LudiiOracle
    from Experiments.cross_game.baseline import AlphaZero, HexPolicy
    from Experiments.cross_game.play import Meter, result_for, search
    from Experiments.cross_game.protocol import read_protocol, settings_for

    args = run.args
    if args.stage not in ("all", "probe"):
        raise PrerequisiteError("Native Hex supports --stage all or probe")
    torch.set_num_threads(1)
    environments = [NativeHex(LudiiOracle(size=n, work=run.output / "java"), n) for n in sizes]
    run.data["native_referee"] = "Hex/environment.py + Hex/rules.py with swap enabled"
    run.difference("The feature shadow uses Ludii 1.3.14; the native rule result governs every real and simulated position.")
    run.difference("Uses the pinned convolutional model, Ludii channel mapping and local Python AlphaZero/PUCT. The distributed C++/JNI trainer, wall-clock schedule and tournament of the paper are replaced.")
    probe = {}
    for env in environments:
        position = env.start()
        actions = position.raw_moves()
        position.apply(actions[0])
        swap = next((move for move in position.raw_moves() if move.isSwap()), None)
        if swap is None:
            raise RuntimeError("Expected native/Ludii swap after the first move")
        position.apply(swap)
        probe[env.id] = {"root_actions": len(actions), "native_decisions_checked": position.steps, "swapped": True}
    run.stage("verified_legal_move_bridge", lambda: probe)
    if args.command == "prepare" or args.stage == "probe":
        return
    protocol, _ = read_protocol(run.root)
    settings = settings_for(protocol, run.root, "smoke" if run.smoke else "pilot")
    budget = 640 if run.smoke else settings.source_steps
    settings = replace(settings, baseline_rollouts=2 if run.smoke else 16)
    run.data["budget"] = {"moves_including_search": budget, "rollouts": settings.baseline_rollouts}
    src, target = environments

    def train(actor, name, seed):
        meters = Meter(budget, phase=name)
        checkpoint = run.output / f"{name}.pt"
        if run.scores.enabled:
            board = {"size": actor.env.size, "swap": True}
            panel = run.scores.native_panel("Hex", board)
            last_moves = -1

            def factory(game_seed):
                position = actor.env.start()
                rng = random.Random(game_seed)
                evaluation_meter = Meter(phase="fixed_evaluation")

                def choose(_board, history, legal):
                    for move in history[position.steps:]:
                        position.raw_moves()
                        position.apply(position._actions[move])

                    position.raw_moves()
                    if set(position._actions) != set(legal):
                        raise ValueError("Fixed-panel Hex moves diverged from the Polygames feature shadow")

                    def predictor(state, moves):
                        logits, value = actor.predict(state, moves, evaluation_meter)
                        return logits.softmax(0).tolist(), value

                    moves, visits = search(position, rng, evaluation_meter, settings.baseline_rollouts,
                                           settings.max_moves, predictor)
                    chosen = moves[max(range(len(moves)), key=visits.__getitem__)]
                    return next(key for key in legal if position._actions[key].equals(chosen))

                return Player(choose)

            def measure(progress, path, *, saved=False):
                nonlocal last_moves
                moves = meters.counts["moves"]
                if moves == last_moves:
                    return
                last_moves = moves
                if not saved:
                    actor.save(path, source=actor.env.id, steps=progress)
                run.scores.native_point(panel, name, factory, progress=progress, steps=moves,
                                        checkpoint=path.name, training={"search_moves": meters.counts["search_moves"]},
                                        inference=f"Polygames PUCT, {settings.baseline_rollouts} rollouts")

            def halfway(spent):
                if spent >= budget // 2:
                    meters.boundary = None
                    measure(spent, run.output / f"{name}_middle.pt")

            measure(0, run.output / f"{name}_initial.pt")
            meters.boundary = halfway
        AlphaZero(actor, settings, seed).run(meters)
        if meters.spent != budget:
            raise RuntimeError("Target budget not exhausted exactly")
        weight_id = actor.save(checkpoint, source=actor.env.id, steps=budget)
        if run.scores.enabled:
            measure(budget, checkpoint, saved=True)
        return {"checkpoint": checkpoint.name, "weight_sha256": weight_id,
                "compute": dict(meters.counts), "decisions": meters.spent,
                "training_environment_steps": meters.counts["moves"]}

    source = HexPolicy(src, args.seed, args.device)
    scratch = HexPolicy(target, args.seed + 1, args.device)
    run.stage("source_selfplay", lambda: train(source, "source", args.seed))
    run.stage("target_scratch", lambda: train(scratch, "scratch", args.seed + 1))
    zero, mapping = source.transfer(target, args.seed + 1, zero_shot=True)
    fine, _ = source.transfer(target, args.seed + 1, zero_shot=False)
    run.stage("ludii_channel_mapping", lambda: dict(mapping))
    zero.save(run.output / "zero_shot.pt")

    def compete(policy, name, steps, checkpoint, progress):
        records, measured = [], []
        for seat in (1, 2):
            result = None
            meter = Meter(phase="scoring")
            position = target.start()
            rng = random.Random(args.seed + seat)
            seat_plies = [0, 0]
            while (result := result_for(position, settings.max_moves, seat)) is None:
                contestant = policy if position.seat == seat else scratch

                def predictor(state, moves):
                    logits, value = contestant.predict(state, moves, meter)
                    return logits.softmax(0).tolist(), value

                moves, visits = search(position, rng, meter, settings.baseline_rollouts,
                                       settings.max_moves, predictor)
                seat_plies[position.seat - 1] += 1
                meter.apply(position, moves[max(range(len(moves)), key=visits.__getitem__)])
            records.append({"seat": seat, "outcome": result, "decisions": position.steps,
                            "compute": dict(meter.counts)})
            sides = ("Polygames", "Trained scratch") if seat == 1 else ("Trained scratch", "Polygames")
            measured.append(dict(first=sides[0], second=sides[1], candidate_seat=seat, seed=args.seed,
                                 opponent="Trained scratch", opening=[], plies=position.steps, seat_plies=seat_plies,
                                 status="truncated" if result == "C" else "completed",
                                 winner={"W": "Polygames", "L": "Trained scratch"}.get(result)))
        write_json(run.output / f"{name}_vs_scratch.json", records)
        run.scores.from_games("transfer-vs-trained-scratch", "Hex", {"size": target.size, "swap": True},
                              games=measured, progress=progress, steps=steps, checkpoint=checkpoint,
                              protocol={"source": "existing PUCT comparison", "opening": "empty",
                                        "opponent_checkpoint": "scratch.pt", "rollouts": settings.baseline_rollouts})
        return records
    run.stage("zero_shot_vs_scratch", lambda: compete(zero, "zero", 0, "zero_shot.pt", 0))
    fit = run.stage("target_fine_tune", lambda: train(fine, "fine", args.seed + 1))
    run.stage("fine_tune_vs_scratch", lambda: compete(fine, "fine", fit["training_environment_steps"],
                                                       fit["checkpoint"], 1))


def reproduce(run):
    a = run.args
    if a.case not in (None, "fixed-width") or (a.case is not None and run.mode == "project"):
        raise PrerequisiteError("--case fixed-width is available for the original transfer recipe")
    if run.mode == "project" and a.config:
        raise UnsupportedRules("The verified native port supports a Hex-size pair")
    if a.game not in (None, "Hex") and (run.mode == "project" or not a.config):
        raise UnsupportedRules("Choose Hex or supply an original Ludii pair via --config")
    if a.config and a.stage == "probe":
        raise UnsupportedRules("The Java smoke probe covers the paper's Hex-size pair")
    sizes = a.source_size or (7 if run.smoke else 9), a.target_size or (9 if run.smoke else 13)
    if len(set(sizes)) != 2 or any(size not in (7, 9, 11, 13) for size in sizes):
        raise UnsupportedRules("Select two different supported Hex sizes among 7, 9, 11 and 13")
    if run.mode == "original":
        original(run, sizes)
    else:
        project(run, sizes)
