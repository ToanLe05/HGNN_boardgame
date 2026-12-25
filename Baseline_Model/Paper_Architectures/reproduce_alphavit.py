"""AlphaViT author search and learner with interchangeable Othello referees."""

from collections import Counter
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import random
import shutil
import sys
from types import ModuleType

from .reproduction_cli import PrerequisiteError, UnsupportedRules, digest, execute_in, write_json
from .reproduction_registry import ALPHA_GAMES
from .reproduction_scores import Player, milestones, preserve_python_rng


class NativeOthello:
    """Author game API backed by OthelloEnvironment for every simulated ply."""

    def __init__(self, xnum, ynum, connect=0, black=1, white=-1, k_boards=1):
        from Othello.environment import OthelloEnvironment
        from Othello.rules import Board

        if xnum != ynum or connect != 0 or (black, white, k_boards) != (1, -1, 1):
            raise UnsupportedRules("The native Othello bridge supports square 6/8 and the paper's one-board input")
        self._environment, self._board = OthelloEnvironment, Board
        self.num = self.xnum = self.ynum = xnum
        self.black, self.white, self.k_boards = black, white, k_boards
        self.Ini_board()

    def Ini_board(self):
        self.env = self._environment(self._board(size=self.num))

    @property
    def board(self):
        return self.env.board

    @board.setter
    def board(self, board):
        self.env = self._environment(board)

    @property
    def current_player(self):
        return 1 if self.board.turn else -1

    @current_player.setter
    def current_player(self, player):
        if self.current_player != player:
            raise ValueError("MCTS player disagrees with the native state")

    def Get_board(self):
        return self.board.copy()

    def Get_states(self):
        import numpy as np

        points = np.asarray(self.board.points).reshape(self.num, self.num)
        return np.stack((points == self.white, points == self.black,
                         np.full(points.shape, self.board.turn))).astype(np.float32)

    def Get_valid_moves(self, p=None):
        if p is not None and p != self.current_player:
            valid = self.board.placements(p)
        else:
            valid = self.board.legal_moves
        return [(self.num - 1, self.num) if move == "pass" else divmod(int(move), self.num)
                for move in valid]

    def Play_action(self, action):
        x, y = map(int, action)
        self.env.step("pass" if y == self.num else str(x * self.num + y))

    def Check_game_end(self):
        return self.board.outcome() is not None

    def Get_winner(self):
        result = self.board.outcome()
        return None if result is None else (0 if result.winner is None else 1 if result.winner else -1)


@contextmanager
def author_imports(source, run, *, native):
    import ast
    import importlib

    sys.path.insert(0, str(source))
    aliases = {}
    try:
        if importlib.util.find_spec("torchvision") is None:
            source_txt = (source / "nn_alphavit.py").read_text(encoding="utf-8")
            actually_used = {node.id for node in ast.walk(ast.parse(source_txt)) if isinstance(node, ast.Name)}
            if actually_used.intersection({"datasets", "transforms"}):
                raise PrerequisiteError("This version uses torchvision at runtime")
            dummy = ModuleType("torchvision")
            dummy.datasets = dummy.transforms = None
            sys.modules["torchvision"] = aliases["torchvision"] = dummy
            run.difference("The unused torchvision imports were satisfied by an import shim.")
        if native:
            for name in ("Othello66", "Othello_bitboard"):
                module = ModuleType(name)
                module.Othello = NativeOthello
                sys.modules[name] = aliases[name] = module
        yield importlib.import_module("train_mp")
    finally:
        sys.path.remove(str(source))
        for name, module in aliases.items():
            if sys.modules.get(name) is module:
                del sys.modules[name]


def compile_referees(run, source, runtime):
    bundled = run.root / ".venv" / "tools" / "tcc" / "tcc.exe"
    compiler = run.args.compiler or (str(bundled) if bundled.is_file() else None) or next(
        (path for name in ("gcc", "clang", "zig", "tcc") if (path := shutil.which(name))), None)
    if compiler is None:
        raise PrerequisiteError("The author imports C rule libraries. Supply gcc, clang, zig or tcc via --compiler")
    prefix = [compiler, "cc"] if "zig" == Path(compiler).stem.lower() else [compiler]
    flags = ["-shared", "-rdynamic"] if "tcc" in Path(compiler).stem.lower() else ["-shared"]
    if sys.platform != "win32":
        flags.append("-fPIC")
    files = sorted(source.glob("*.c"))
    for path in files:
        run.command(f"compile_{path.stem}", [*prefix, *flags, "-o", runtime / f"{path.stem}.so", path], cwd=runtime)
    return {p.name: digest(p) for p in files}


def visit_target(node, game, dimensions):
    import numpy as np

    width, height = dimensions
    values = np.zeros(width * height + 1, dtype=np.float32)
    for child in node.children:
        m = child.move
        index = m * height if game.startswith("Connect4") else m[0] * height + m[1]
        values[index] = child.n if hasattr(child, "n") else child.nsa
    if not values.sum() > 0:
        raise RuntimeError("MCTS returned no visits")
    return values / values.sum()


def run_training(run, src, working, cases, *, native):
    import numpy as np
    import torch
    from unittest.mock import patch

    from hgnn_boardgame.population import state_hash
    from hgnn_boardgame.storage import atomic_torch_save

    torch.set_num_threads(1 if run.smoke else torch.get_num_threads())
    np.random.seed(run.args.seed)
    random.seed(run.args.seed)
    torch.manual_seed(run.args.seed)
    if run.args.device.startswith("cuda") and not torch.cuda.is_available():
        raise PrerequisiteError("Selected a CUDA device without local CUDA support")
    with execute_in(working), author_imports(src, run, native=native) as author:
        params = author.Parameters()
        if run.args.case == "deep":
            params.num_layers = 8
        if run.smoke:
            params.num_mcts_sims = dict.fromkeys(params.num_mcts_sims, 3)
            params.input_size, params.batch_size = 9, 8
            params.num_games = dict.fromkeys(params.num_games, 1)
        wrapper = author.NNetWrapper(params, device=run.args.device)
        if run.args.checkpoint:
            wrapper.net.load_state_dict(torch.load(run.args.checkpoint, map_location="cpu", weights_only=True),
                                        strict=True)
        fitted_hash = state_hash(wrapper.net.state_dict())
        trainer = author.Train.__new__(author.Train)
        trainer.params, trainer.net = params, wrapper

        def game_factory(game):
            factory = (author.Othello66 if game == "Othello66" else author.Othello if game == "Othello"
                       else author.Connect4 if game.startswith("Connect4") else author.Gomoku)
            return factory(params.board_x[game], params.board_y[game], params.connect[game],
                           params.black, params.white, params.k_boards)

        def classical(game, board, sims):
            names = {"Othello66": "othello66", "Othello": "othello"}
            base = names.get(game, "connect4" if game.startswith("Connect4") else "gomoku")
            from importlib import import_module

            engine = import_module(f"classical_MCTS_{base}").MCTS(board)
            engine.num_sim = sims
            return engine

        def random_play(game, sims):
            board = game_factory(game)
            states, policies = [], []
            while not board.Check_game_end():
                states.append(board.Get_states())
                search = classical(game, board, sims)
                move = search.Run()
                policies.append(visit_target(search.root, game, (params.board_x[game], params.board_y[game])))
                board.Play_action(move)
            return states, policies, np.full(len(states), board.Get_winner(), dtype=np.float32)

        def add(queues, game, states, policies, values):
            augment = trainer.Augment_data_connect4 if game.startswith("Connect4") else trainer.Augment_data
            rows = augment(states, policies, values, params.board_x[game], params.board_y[game])
            for buffer, values in zip(queues[game], rows, strict=True):
                for row in values:
                    buffer.add(row)
            return len(rows[0])

        def evaluate(game, sims):
            wins = Counter()
            moves, games = [], []
            for seat in (1, -1):
                board = game_factory(game)
                played = 0
                seat_plies = [0, 0]
                params.opening = params.opening_test
                while not board.Check_game_end():
                    played += 1
                    seat_plies[0 if board.current_player == 1 else 1] += 1
                    if board.current_player == seat:
                        search = author.A_MCTS(game=board, net=wrapper, game_name=game, params=params)
                        search.num_moves = played
                        decision = search.Run()
                    else:
                        decision = classical(game, board, sims).Run()
                    board.Play_action(decision)
                winner = board.Get_winner()
                wins[{seat: "win", -seat: "loss", 0: "draw"}[winner]] += 1
                moves.append(played)
                opponent = f"Author classical MCTS ({sims})"
                order = ("AlphaViT", opponent) if seat == 1 else (opponent, "AlphaViT")
                games.append(dict(first=order[0], second=order[1], candidate_seat=1 if seat == 1 else 2,
                                  opponent=opponent, seed=run.args.seed, opening=[], plies=played, seat_plies=seat_plies,
                                  status="completed", winner=None if not winner else order[0 if winner == 1 else 1]))
            return {"games": 2, "outcomes": dict(wins), "plies": moves, "opponent_simulations": sims, "matches": games}

        def fixed_factory(game):
            size = params.board_x[game]

            def create(seed):
                random.seed(seed)
                np.random.seed(seed % 2**32)
                position = game_factory(game)
                applied = 0

                def encode_move(xy):
                    x, y = map(int, xy)
                    return "pass" if y == size else str(x * size + y)

                def choose(board, history, legal):
                    nonlocal applied
                    if native:
                        position.board = board.copy()
                    else:
                        for name in history[applied:]:
                            decision = (size - 1, size) if name == "pass" else divmod(int(name), size)
                            valid = {tuple(map(int, xy)) for xy in position.Get_valid_moves()}
                            if decision not in valid:
                                raise ValueError("Native history is illegal for the author rules")
                            position.Play_action(decision)
                            applied += 1
                    if {encode_move(xy) for xy in position.Get_valid_moves()} != set(legal):
                        raise ValueError("The checkpoint's Othello rules disagree with the fixed-panel position")
                    search = author.A_MCTS(game=position, net=wrapper, game_name=game, params=params)
                    search.num_moves = len(history) + 1
                    return encode_move(search.Run())

                return Player(choose)

            return create

        results = []
        for stage_index, games in enumerate(cases):
            params.games = games
            prefix = f"schedule_{stage_index + 1}"
            phase_steps = dict.fromkeys(games, 0)
            teacher_steps = dict.fromkeys(games, 0)
            panels = {}
            if run.scores.enabled:
                for game in games:
                    if game in ("Othello", "Othello66"):
                        panels[game] = run.scores.native_panel("Othello", {"size": params.board_x[game]})
                    else:
                        run.scores.note(f"{game} uses the author classical MCTS comparator.")

            def training_counts(game):
                return {"bootstrap_moves": teacher_steps[game],
                        "selfplay_moves": phase_steps[game] - teacher_steps[game],
                        "all_games_environment_steps": sum(phase_steps.values())}

            def record_classical(results, progress, weights):
                for game, result in results.items():
                    board = {"rows": params.board_x[game], "columns": params.board_y[game],
                             "connect": params.connect[game]}
                    run.scores.from_games(f"{prefix}/{game}/author-mcts", game, board, games=result["matches"],
                                         progress=progress, steps=phase_steps[game], checkpoint=weights,
                                         protocol={"source": "runner classical MCTS",
                                                   "rules": "project" if native else "author",
                                                   "simulations": result["opponent_simulations"]},
                                         training=training_counts(game))

            def record_fixed(progress, weights):
                if not panels:
                    return
                np_state = np.random.get_state()
                training = wrapper.net.training
                opening = params.opening
                try:
                    with preserve_python_rng():
                        params.opening = params.opening_test
                        for game, panel in panels.items():
                            run.scores.native_point(panel, f"{prefix}/{game}/fixed", fixed_factory(game),
                                                    progress=progress, steps=phase_steps[game], checkpoint=weights,
                                                    training=training_counts(game),
                                                    inference="AlphaViT neural MCTS with native legal-action checks")
                finally:
                    params.opening = opening
                    wrapper.net.train(training)
                    np.random.set_state(np_state)

            initial_weights = run.output / "weights" / f"{prefix}_initial.pt"
            if stage_index or run.args.checkpoint or panels:
                atomic_torch_save(wrapper.net.state_dict(), initial_weights)
            if stage_index or run.args.checkpoint:
                result = run.stage(prefix + "_zero_shot", lambda: {
                    game: evaluate(game, 2 if run.smoke else 100) for game in games
                })
                record_classical(result, 0, initial_weights)
            if panels and len(games) == 1:
                wrapper.net.game_token = params.game_token[games[0]]
            record_fixed(0, initial_weights)
            queues = {g: tuple(author.RingBuffer(params.input_size) for _ in range(3)) for g in games}
            warm_sims = 2 if run.smoke else 100

            def bootstrap():
                report = {}
                for game in games:
                    n, original, games_played = 0, 0, 0
                    while len(queues[game][0].Get_buffer_start_end()) < params.input_size - 1:
                        x, p, v = random_play(game, warm_sims)
                        n += add(queues, game, x, p, v)
                        original += len(x)
                        games_played += 1
                    report[game] = {"games": games_played, "positions": original, "augmented": n,
                                    "queue_entries": len(queues[game][0].Get_buffer_start_end()), "mcts": warm_sims}
                return report
            boot = run.stage(prefix + "_bootstrap", bootstrap)
            for game in games:
                phase_steps[game] = teacher_steps[game] = boot[game]["positions"]
            # Training is performed by the upstream wrapper. For the
            # single-task schedule explicitly initialize the game token.
            wrapper.device = run.args.device
            if len(games) == 1:
                wrapper.net.game_token = params.game_token[games[0]]
            iterations = 2 if run.smoke else params.num_iterations
            losses = []

            def fit():
                for iteration in range(1, iterations + 1):
                    if iteration > 1:
                        schedule = [[board_player, board_player, game] for game in games
                                    for _ in range(params.num_games[game]) for board_player in ("alphazero",)]
                        ids, boards, policies, values = trainer.self_play(wrapper.device, schedule)
                        for game in games:
                            chosen = [i for i, name in enumerate(ids) if name == game]
                            phase_steps[game] += len(chosen)
                            add(queues, game, [boards[i] for i in chosen],
                                [policies[i] for i in chosen], np.asarray(values)[chosen])
                    original_loader = torch.utils.data.DataLoader
                    def local_loader(*args, **kwargs):
                        if run.smoke:
                            kwargs.update(num_workers=0, pin_memory=False)
                        return original_loader(*args, **kwargs)

                    # Forward the game token through the author's DataParallel
                    # wrapper so each game's minibatch receives its own token.
                    class ParallelWithToken(torch.nn.DataParallel):
                        @property
                        def game_token(self):
                            return self.module.game_token

                        @game_token.setter
                        def game_token(self, value):
                            self.module.game_token = value

                    with patch.object(torch.utils.data, "DataLoader", local_loader), patch.object(
                            torch.nn, "DataParallel", ParallelWithToken):
                        wrapper.train(
                            {g: queues[g][0] for g in games}, {g: queues[g][1] for g in games},
                            {g: queues[g][2] for g in games}, games,
                        )
                    losses.append({"iteration": iteration, "policy_loss": wrapper.lo_pi,
                                   "value_loss": wrapper.lo_v, "total_loss": wrapper.total_loss,
                                   "training_environment_steps": dict(phase_steps)})
                    fixed_point = bool(panels) and iteration in milestones(iterations)
                    paper_point = not run.smoke and iteration % params.checkpoint_interval == 0
                    weights = run.output / "weights" / f"{prefix}_{iteration:04d}.pt"
                    if iteration in params.savepoint_intervals or iteration == iterations or fixed_point or paper_point:
                        atomic_torch_save(wrapper.net.state_dict(), weights)
                    if paper_point:
                        losses[-1]["paired_mcts100"] = {game: evaluate(game, 100) for game in games}
                        if iteration != iterations:
                            record_classical(losses[-1]["paired_mcts100"], iteration, weights)
                    if fixed_point:
                        record_fixed(iteration, weights)
                    write_json(run.output / f"{prefix}_learning.json", losses)
                return {"updates": len(losses), "last_loss": losses[-1], "architecture_layers": params.num_layers}
            run.stage(prefix + "_self_play_augmented_adamw", fit)
            measured = run.stage(prefix + "_paired_evaluation", lambda: {
                game: evaluate(game, 2 if run.smoke else 100) for game in games
            })
            record_classical(measured, iterations, run.output / "weights" / f"{prefix}_{iterations:04d}.pt")
            results.append(measured)
        final_hash = state_hash(wrapper.net.state_dict())
        if final_hash == fitted_hash:
            raise RuntimeError("No AlphaViT parameter changed after fitting")
        run.data.update(initial_weights_sha256=fitted_hash, final_weights_sha256=final_hash,
                        fitted=results)


def reproduce(run):
    a = run.args
    if a.stage != "all":
        raise PrerequisiteError("AlphaViT executes the complete case via --stage all")
    if a.case not in (None, "single", "transfer", "multi", "deep"):
        raise PrerequisiteError("Use --case single, transfer, multi or deep")
    native = run.mode == "project"
    if native and a.case == "multi":
        raise UnsupportedRules("Connect4 and Gomoku are absent from the native project roster")
    token = "Othello66" if (a.target_size or 6) == 6 else "Othello"
    if native and a.target_size not in (None, 6, 8):
        raise UnsupportedRules("Othello paper sizes are 6 and 8 only")
    label = token if native else (a.game or token)
    if label not in ALPHA_GAMES:
        raise PrerequisiteError(f"Choose an AlphaViT paper game from {ALPHA_GAMES}")
    if a.case == "transfer":
        if a.source_size not in (None, 6) or a.target_size not in (None, 8) or not label.startswith("Othello"):
            raise PrerequisiteError("This transfer recipe is Othello66 to Othello8")
        cases = [["Othello"]] if a.checkpoint else [["Othello66"], ["Othello"]]
    else:
        cases = [["Connect4", "Gomoku", "Othello"]] if a.case == "multi" else [[label]]
    source = run.source() / "AlphaViT"
    run.data["scheduled_games"] = cases
    working = run.output / "runtime"
    working.mkdir()
    if not native:
        run.stage("compile_author_rules", lambda: compile_referees(run, source, working))
    else:
        # C Connect4/Gomoku helpers are imported by the upstream trainer even
        # with an Othello-only schedule. They are never a project referee.
        run.stage("compile_unused_game_imports", lambda: compile_referees(run, source, working))
        run.data["native_referee"] = "Othello/environment.py + Othello/rules.py"
        run.difference("All self-play, search and evaluation calls for Othello use the native board via the author game API.")
    if a.command == "prepare":
        return
    run.difference("One-process orchestration around the author's MCTS, augmentations and NNetWrapper.")
    run.difference("The released learner uses AdamW, as in Table A1. The final league is replaced with a named paired MCTS check.")
    if run.smoke:
        run.difference("Reduced bootstrap and neural rollouts, two fit iterations, a small queue and in-process data loading.")
    run_training(run, source, working, cases, native=native)
