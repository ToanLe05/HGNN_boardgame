"""GraphDQN author stages and the native no-swap Hex bridge."""

from argparse import Namespace
from difflib import unified_diff
from pathlib import Path
import json
import random
import shutil

from .reproduction_cli import PrerequisiteError, UnsupportedRules, digest, prepare_archive, write_json
from .reproduction_registry import RAINBOW_REVISION
from .reproduction_scores import Player, milestones

RAINBOW_ARCHIVE = "6b5bc97e942f326247849a553124b69f690a94b4cec39c55810359a4320bdc66"
ARMS = {
    "gnn-s": ("modern_two_headed", 7, 10, 35, False),
    "gnn-l": ("modern_two_headed", 11, 15, 110, False),
    "fcn-s": ("fully_conv", 7, 10, 22, True),
    "fcn-l": ("unet", 11, 10, 22, True),
}
CHECKPOINTS = {
    "gnn-s": "checkpoints/gnn_7x7/7/checkpoint_14395392.pt",
    "gnn-l": "checkpoints/rainbow_gnn_11x11/11/checkpoint_44085888.pt",
}
EVAL_CNN = {
    "gnn-s": ("fcn-s", "checkpoints/cnn_7x7_fully_conv/7/checkpoint_37488000.pt", True),
    "gnn-l": ("fcn-l", "checkpoints/rainbow_cnn_11x11/11/checkpoint_65978880.pt", False),
}


def rainbow_source(run):
    path, provenance = prepare_archive(run.cache, "yannikkellerde/Rainbow", RAINBOW_REVISION,
                                       RAINBOW_ARCHIVE, run.args.aux)
    run.data["trainer"] = {**provenance, "path": str(path)}
    return path


def trainer_flags(arm, args, smoke):
    architecture, size, layers, width, cnn = ARMS[arm]
    flags = dict(batch_size=8 if smoke else 256, buffer_size=512 if smoke else 260000,
                 training_frames=256 if smoke else 200000000, cnn_mode=cnn, use_amp=False,
                 hex_size=args.source_size or size, norm=False, model_name=architecture,
                 prune_exploratories=True, grow=False, burnin=16 if smoke else 20000,
                 prioritized_er=True, prioritized_er_beta0=.6, prioritized_er_time=0,
                 init_eps=.12, final_eps=.05, eps_decay_frames=100000, lr=.0004, loss_fn="mse",
                 parallel_envs=2 if smoke else 128, n_step=2, gamma=.97, noisy_dqn=False,
                 use_wandb=False, num_layers=layers, hidden_channels=width, num_head_layers=2, seed=args.seed)
    if cnn:
        flags["cnn_hex_size"] = flags["hex_size"]
        flags["cnn_body_filters"] = width
    return flags


def native_factory(author_class):
    """Preserve the author's graph view and get_transitions in the trained port."""
    from Hex.environment import HexEnvironment
    from Hex.rules import Board, move_name

    class NativeGraphHex(author_class):
        def __init__(self, size, *args, **kwargs):
            super().__init__(size, *args, **kwargs)
            self.native = HexEnvironment(Board(size=size, swap=False))

        def make_move(self, square_node, force_color=None, remove_dead_and_captured=False):
            count = len(self.native.board.moves)
            maker = self.onturn == "m" if force_color is None else force_color == "m"
            # The author manager starts a new episode on the current global turn.
            if count == 0 and self.native.board.turn != maker:
                n = self.native.board.size
                self.native = HexEnvironment(Board(size=n, turn=maker, swap=False))
            if self.native.board.turn != maker:
                raise ValueError("The Shannon turn disagrees with native Hex")
            cell = self.board.vertex_index_to_board_index[int(square_node)]
            self.native.step(move_name(cell, self.native.board.size), return_observation=False)
            super().make_move(square_node, force_color=force_color, remove_dead_and_captured=False)

        def who_won(self):
            if not hasattr(self, "native"):
                return super().who_won()
            outcome = self.native.outcome()
            return None if outcome is None else ("m" if outcome.winner else "b")

    return NativeGraphHex


def require_graph_runtime(run, source):
    try:
        run.command("graph_tool_preflight", [
            run.python, "-c", "import graph_tool.all, torch_geometric, torch_scatter, torch_sparse",
        ], cwd=source)
    except RuntimeError as error:
        raise PrerequisiteError("The official GraphDQN requires graph-tool with matching PyG native extensions") from error


def graph_model_overlay(run, source, rainbow=None, *, evaluation=False, score_checkpoints=False):
    """Preserve the author's graph reductions and gradient diagnostics on this runtime."""
    overlay = run.output / "runtime-source"
    shutil.copytree(source / "graph_game", overlay / "graph_game", ignore=shutil.ignore_patterns("__pycache__"))
    definition = "        self.final_conv_acts.register_hook(self.activations_hook)"
    filter_vertex = "        self.view.vp.f[square_node] = False"
    reduction = "            self.dead_and_captured(set(self.view.iter_all_neighbors(square_node)).union(change_set),True)"
    updates = {
        "GN0/models.py": ((definition, "        if self.final_conv_acts.requires_grad:\n    " + definition),),
        "graph_game/shannon_node_switching_game.py": (
            (filter_vertex, "        if remove_dead_and_captured:\n"
             "            affected = set(self.view.iter_all_neighbors(square_node))\n" + filter_vertex),
            (reduction, "            self.dead_and_captured(affected.union(change_set),True)"),
        ),
    }
    if evaluation:
        # The Elo helper predates the released GNN-S/L and FCN-S checkpoints.
        updates["GN0/RainbowDQN/evaluate_elo.py"] = (
            ("cnn_hex_size=None, gao_style=False,border_fill=True):",
             "cnn_hex_size=None, gao_style=False,border_fill=True,cnn_flip=False):"),
            ('"border_fill":border_fill}', '"border_fill":border_fill,"cnn_flip":cnn_flip}'),
            ('self.players[current_player]["cnn_hex_size"],flip=False',
             'self.players[current_player]["cnn_hex_size"],flip=self.players[current_player]["cnn_flip"]'),
            ("need_backmap=True,old_style=True) for game in games",
             "need_backmap=True,old_style=False) for game in games"),
            ("actions = [random.choice(g.get_actions()) for g in games]\n"
             "                            actions = [datas[i].backmap[actions[i]].item() for i in range(len(actions))]",
             "actions = [int(random.choice(g.get_actions())) for g in games]"),
            ("action_values[start+2:fin]", "action_values[start:fin]"),
            ("actions.append(2)", "actions.append(0)"),
            ("torch.argmax(action_part)+2", "torch.argmax(action_part)"),
            ("action = sample+2", "action = sample"),
        )
        run.difference("Author Elo uses the released checkpoint's CNN flip planes and the newer Shannon graph encoding. Action indices start at zero because terminal nodes are encoded as features.")
    if rainbow is not None:
        updates["common/rainbow.py"] = (
            ("torch.from_numpy(weights).cuda()", "torch.from_numpy(weights).to(reward.device)"),
        )
        updates["train.py"] = (
            ("(game_frame + args.parallel_envs) * args.frame_skip", "game_frame + args.parallel_envs"),
        )
        if score_checkpoints:
            start = """    from pathlib import Path as ScorePath
    from Baseline_Model.Paper_Architectures.reproduction_scores import milestones
    score_folder = ScorePath("win_score_checkpoints")
    score_folder.mkdir(exist_ok=True)
    score_iterations = milestones(args.training_frames // args.parallel_envs + 1)

    def save_score_checkpoint(steps):
        torch.save({"args": args, "state_dict": rainbow.q_policy.state_dict()},
                   score_folder / ("actions_%012d.pt" % steps))

    save_score_checkpoint(0)
"""
            step = """            score_iteration = game_frame // args.parallel_envs + 1
            if score_iteration in score_iterations:
                save_score_checkpoint(game_frame + args.parallel_envs)

"""
            updates["train.py"] += (("    # main training loop:\n", start + "    # main training loop:\n"),
                                    ("            bar.text = ", step + "            bar.text = "))
    differences = []
    for relative, edits in updates.items():
        upstream = rainbow if relative in ("common/rainbow.py", "train.py") else source
        original = (upstream / relative).read_text(encoding="utf-8")
        patched = original
        for before, after in edits:
            if patched.count(before) != 1:
                raise PrerequisiteError(f"The pinned graph runtime source has changed: {relative}")
            patched = patched.replace(before, after)
        target = overlay / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(patched, encoding="utf-8")
        differences.extend(unified_diff(original.splitlines(keepends=True), patched.splitlines(keepends=True),
                                        fromfile=f"a/{relative}", tofile=f"b/{relative}"))
    (run.output / "graph-runtime.patch").write_text("".join(differences), encoding="utf-8")
    run.difference("The diagnostic hook requires gradients and neighbors of a played vertex are read before filtering it. The original reductions, forward, loss and optimizer stay in place.")
    return overlay


def gnn_train(run, source, rainbow, arm):
    require_graph_runtime(run, source)
    flags = trainer_flags(arm, run.args, run.smoke)
    scoring = run.scores.enabled and arm in CHECKPOINTS
    overlay = graph_model_overlay(run, source, rainbow, score_checkpoints=scoring)
    run.difference("Prioritized replay weights use the reward device. The final frame counter counts Hex moves directly.")
    board = {"size": flags["hex_size"], "swap": False}
    panel = run.scores.native_panel("Hex", board) if scoring else None
    if not scoring:
        run.scores.note("Rainbow checkpoints require --win-score with a GNN-S/L arm for a fixed-opponent curve.")
    run.data["training_flags"] = flags
    argv = [f"--{key}={value}" for key, value in flags.items()]
    command = [
        "import graph_tool.all,runpy,sys,torch",
        "from Baseline_Model.Paper_Architectures.reproduce_gnn_hex import checkpoint_data_types",
        "torch.serialization.add_safe_globals(checkpoint_data_types())",
    ]
    if run.mode == "project":
        run.difference("The author Rainbow manager still builds the Shannon observation. Native Hex steps and results replace the graph referee; dead/captured reductions are disabled.")
        command += [
            "from graph_game import graph_tools_games as games",
            "from Baseline_Model.Paper_Architectures.reproduce_gnn_hex import native_factory",
            "games.Hex_game=native_factory(games.Hex_game)",
        ]
    if run.smoke:
        command += [
            "from torch.optim.optimizer import register_optimizer_step_post_hook",
            "import alive_progress,wandb",
            "initialize_wandb = wandb.init",
            "wandb.init = lambda *args,**kwargs: initialize_wandb(*args,**{**kwargs,'mode':'disabled'})",
            "progress_bar = alive_progress.alive_bar",
            "alive_progress.alive_bar = lambda *args,**kwargs: progress_bar(*args,**{**kwargs,'disable':True})",
            "steps = []",
            "hook = register_optimizer_step_post_hook(lambda *_: steps.append(1))",
        ]
    command += ["script=sys.argv[1]", "sys.argv=sys.argv[1:]", "runpy.run_path(script,run_name='__main__')"]
    if run.smoke:
        command += ["hook.remove()", "assert steps, 'No optimizer steps'", "print('Optimizer steps:',len(steps))"]
    logging = "disabled in smoke" if run.smoke else "offline"
    run.difference(f"W&B logging is {logging}. The Rainbow revision and training flags are recorded.")
    result = run.command("author_graphdqn_train", [run.python, "-B", "-c", "; ".join(command),
                                                  overlay / "train.py", *argv], cwd=run.output,
                         python_paths=[overlay, source, rainbow])
    if panel is not None:
        checkpoints = sorted((run.output / "win_score_checkpoints").glob("actions_*.pt"))
        expected_end = (flags["training_frames"] // flags["parallel_envs"] + 1) * flags["parallel_envs"]
        expected_actions = sorted(i * flags["parallel_envs"] for i in milestones(expected_end // flags["parallel_envs"]))
        measured_actions = [int(path.stem.split("_")[-1]) for path in checkpoints]
        if measured_actions != expected_actions:
            raise RuntimeError("The Rainbow action checkpoint schedule is incomplete")
        for actions, path in zip(measured_actions, checkpoints, strict=True):
            _, select = native_selector(path, board["size"])
            run.scores.native_point(panel, f"rainbow-{arm}", lambda _: Player(select),
                                    progress=actions, steps=actions, checkpoint=path,
                                    inference="greedy GraphSAGE Q on common native no-swap Hex",
                                    training={"referee": "Shannon" if run.mode == "original" else "native Hex"})
    return result


def author_evaluation(args):
    """Child process using the author's long-range task and Hex tournament."""
    import graph_tool.all
    import torch
    from GN0.models import get_pre_defined
    from GN0.RainbowDQN.evaluate_elo import Elo_handler
    from GN0.tests.test_models_on_long_range_task import test_on_long_range_tasks

    rainbow, arm, result, seed, smoke, target_size = args
    rainbow, result = Path(rainbow), Path(result)
    seed = int(seed)
    smoke = smoke == "1"
    random.seed(seed)
    torch.manual_seed(seed)
    cnn, cnn_path, flip = EVAL_CNN[arm]
    checkpoints = {arm: rainbow / CHECKPOINTS[arm], cnn: rainbow / cnn_path}
    models = {}
    problems = {}
    size = ARMS[arm][1]
    league = Elo_handler(size, device="cpu", k=2)
    for name, path in checkpoints.items():
        config, parameters = weights_from_checkpoint(path)
        architecture, _, _, _, is_cnn = ARMS[name]
        model = get_pre_defined(architecture, config)
        model.load_state_dict(parameters, strict=True)
        league.add_player(name=name, model=model, simple=False, uses_empty_model=False,
                          cnn=is_cnn, cnn_hex_size=None, cnn_flip=is_cnn and flip)
        problems[name] = test_on_long_range_tasks(
            model, is_cnn, 8, 9 if smoke else 25, is_cnn and flip,
        )
        models[name] = {"source": str(path), "sha256": digest(path)}

    games = []
    sizes = (size,) if smoke else range(5 if size == 7 else 8, 14 if size == 7 else 20)
    if smoke and target_size:
        sizes = tuple(dict.fromkeys((size, int(target_size))))
    for n in sizes:
        league.size = n
        limit = 2 if smoke else None
        games.append({"size": n, "gnn_maker": league.play_some_games(arm, cnn, limit, 0),
                      "cnn_maker": league.play_some_games(cnn, arm, limit, 0)})
    write_json(result, {"checkpoints": models, "long_range_errors": problems, "size_transfer": games})



def checkpoint_data_types():
    import numpy as np

    # The author checkpoint stores Namespace arguments and NumPy scalar metrics.
    scalar = np._core.multiarray.scalar if hasattr(np, "_core") else np.core.multiarray.scalar
    types = [Namespace, np.dtype, scalar, (scalar, "numpy.core.multiarray.scalar")]
    types += [type(np.dtype(kind)) for kind in ("float64", "float32", "int64", "int32", "bool", "float16")]
    return types


def weights_from_checkpoint(path):
    import torch

    with torch.serialization.safe_globals(checkpoint_data_types()):
        saved = torch.load(path, map_location="cpu", weights_only=True)
    params = saved["state_dict"]
    if not params or any(not isinstance(x, torch.Tensor) for x in params.values()):
        raise ValueError("Expected the published tensor state_dict")
    return saved["args"], params


class TensorCheckpoint:
    """Read the no-norm GNN-S/L GraphSAGE equations with published parameters."""

    def __init__(self, parameters, config):
        if config.norm or config.noisy_dqn or config.model_name != "modern_two_headed":
            raise PrerequisiteError("The portable path accepts the released no-norm GraphSAGE GNN-S/L")
        self.params, self.config = parameters, config

    def linear(self, x, prefix, bias=True):
        from torch.nn.functional import linear

        return linear(x, self.params[prefix + ".weight"], self.params[prefix + ".bias"] if bias else None)

    def convs(self, x, edges, layers, prefix):
        src, dst = edges
        degree = dst.bincount(minlength=len(x)).clamp_min(1).unsqueeze(1)
        for i in range(layers):
            base = f"{prefix}.convs.{i}"
            mean = x.new_zeros(x.shape).index_add(0, dst, x[src]) / degree
            x = (self.linear(mean, base + ".lin_l") + self.linear(x, base + ".lin_r", bias=False)).relu()
        return x

    def values(self, x, edge_index):
        import torch

        body = self.convs(x[:, :2], edge_index, self.config.num_layers, "gnn")
        name = "maker_head" if bool(x[0, 2]) else "breaker_head"
        head = self.convs(body, edge_index, self.config.num_head_layers, name + ".gnn")
        advantages = 2 * self.linear(head, name + ".linear").tanh().flatten()
        summary = torch.cat((head.sum(0), head.max(0).values, head.min(0).values, head.mean(0)))
        value = self.linear(
            self.linear(summary, name + ".value_head.layers.0").relu(),
            name + ".value_head.layers.1",
        ).tanh()
        return value + (advantages - advantages.mean())


def native_selector(path, size):
    import torch
    from Hex.rules import move_site
    from .GNN_Hex.adapter import graph_input

    config, parameters = weights_from_checkpoint(path)
    net = TensorCheckpoint(parameters, config)
    def choose(board, _history, legal):
        x, edge_index, map_cells = graph_input(board)
        with torch.no_grad():
            predicted = net.values(x, edge_index)
        if len(predicted) != len(legal) or not torch.isfinite(predicted).all():
            raise RuntimeError("The Q head does not cover each native legal move")
        return max(legal, key=lambda move: float(predicted[map_cells[move_site(move, size)]]))

    return config, choose


def project_checkpoint(run, rainbow, arm):
    import torch
    from Hex.environment import HexEnvironment
    from Hex.rules import Board

    torch.set_num_threads(1)
    path = run.args.checkpoint or (rainbow / CHECKPOINTS[arm])
    size = run.args.target_size or 9
    if size not in (7, 9, 11, 13):
        raise UnsupportedRules("Choose a native evaluation size among 7/9/11/13")
    config, choose = native_selector(path, size)
    rng = random.Random(run.args.seed)
    rows = []
    measured = []
    for i in range(run.args.limit or 2):
        env = HexEnvironment(Board(size=size, swap=False))
        sides = i % 2 == 0
        history = []
        seat_plies = [0, 0]
        while (end := env.outcome()) is None:
            legal = tuple(env.board.legal_moves)
            seat = 0 if env.board.turn else 1
            move = choose(env.board, history, legal) if env.board.turn == sides else rng.choice(legal)
            env.step(move, return_observation=False)
            seat_plies[seat] += 1
            history.append(move)
        rows.append({"winner": end.result(), "gnn_first": sides, "moves": history, "plies": len(history)})
        seats = ("GNN", "Random") if sides else ("Random", "GNN")
        measured.append(dict(first=seats[0], second=seats[1], candidate_seat=1 if sides else 2,
                             opponent="Random", opening=[], seed=run.args.seed, plies=len(history),
                             seat_plies=seat_plies, moves=history, status="completed",
                             winner=None if end.winner is None else seats[0 if end.winner else 1]))
    report = {"checkpoint": str(path), "sha256": digest(path), "release_training_frame": int(
        path.stem.split("_")[-1]) if run.args.checkpoint is None else None,
        "source_board_size": int(config.hex_size), "native_board_size": size, "games": rows}
    write_json(run.output / "native_checkpoint_games.json", report)
    board = {"size": size, "swap": False}
    run.scores.from_games(f"hex{size}-checkpoint-probe", "Hex", board, games=measured,
                          progress=0, steps=None, checkpoint=path,
                          protocol={"source": "existing native checkpoint probe", "opening": "empty"},
                          training={"released_checkpoint_frame": report["release_training_frame"]})
    if run.scores.enabled:
        panel = run.scores.native_panel("Hex", board)
        run.scores.native_point(panel, f"hex{size}-released", lambda _: Player(choose),
                                progress=0, steps=None, checkpoint=path, inference="greedy GraphSAGE Q")
    return report


def reproduce(run):
    a = run.args
    arm = a.case or "gnn-s"
    if a.stage not in ("all", "train", "original-eval", "native-eval", "graphara-trainer", "graphara-generator"):
        raise PrerequisiteError("Select a GraphDQN or GraphAra stage from the guide")
    if a.game not in (None, "Hex") or arm not in ARMS:
        raise UnsupportedRules("The published DQN task is Hex; use gnn-s/gnn-l/fcn-s/fcn-l")
    source = run.source()
    rainbow = rainbow_source(run)
    if a.command == "prepare":
        run.stage("pinned_sources", lambda: {"graph_engine": str(source), "trainer": str(rainbow)})
        return
    stage = a.stage
    if stage == "all":
        if run.mode == "project" and run.smoke:
            stage = "native-eval"
        else:
            stage = "train"
    if stage.startswith("graphara"):
        if run.mode == "project":
            raise UnsupportedRules("GraphAra C++ does not expose this native Python referee")
        if not a.checkout:
            raise PrerequisiteError("Use --checkout with the author's compiled C++ GraphAra runtime")
        arguments = [run.python, "-B", "-m", "rl_loop", "--device-id=0"]
        if stage == "graphara-trainer":
            arguments.append("--trainer")
        run.stage(stage, lambda: run.command(stage, arguments, cwd=a.checkout))
    elif stage == "native-eval":
        if run.mode != "project" or arm not in CHECKPOINTS:
            raise UnsupportedRules("The native checkpoint probe supports GraphSAGE GNN-S/L")
        run.data["native_referee"] = "Hex/environment.py + Hex/rules.py, swap=False"
        run.difference("Evaluates released tensor checkpoints with equivalent no-norm GraphSAGE operations on native, unpruned states against a random opponent.")
        run.difference("The checkpoint probe does not perform Rainbow training, MoHex Elo or the author's long-range task.")
        run.stage("native_checkpoint_play", lambda: project_checkpoint(run, rainbow, arm))
    elif stage == "original-eval":
        if run.mode != "original":
            raise UnsupportedRules("The released long-range and size-transfer figures use the Shannon referee")
        gnn_arm = "gnn-s" if arm.endswith("-s") else "gnn-l"

        def evaluate():
            require_graph_runtime(run, source)
            overlay = graph_model_overlay(run, source, evaluation=True)
            output = run.output / "author_checkpoint_evaluation.json"
            command = (
                "import sys; from Baseline_Model.Paper_Architectures.reproduce_gnn_hex "
                "import author_evaluation; author_evaluation(sys.argv[1:])"
            )
            run.command("author_checkpoint_evaluation", [run.python, "-B", "-c", command,
                        rainbow, gnn_arm, output, a.seed, int(run.smoke), a.target_size or ""],
                        cwd=run.output, python_paths=[overlay, source, rainbow])
            return json.loads(output.read_text(encoding="utf-8"))

        run.difference("Uses the released GNN/FCN pairs for the author's long-range and board-size match functions; the separately named Gao/thesis checkpoints and MoHex tournament are not included.")
        report = run.stage("author_shannon_evaluation", evaluate)
        cnn = EVAL_CNN[gnn_arm][0]
        checkpoint = rainbow / CHECKPOINTS[gnn_arm]
        for matchup in report["size_transfer"]:
            wins = sum(matchup[role][gnn_arm] for role in ("gnn_maker", "cnn_maker"))
            losses = sum(matchup[role][cnn] for role in ("gnn_maker", "cnn_maker"))
            games = wins + losses
            if not games:
                continue
            score = wins / games
            result = dict(wins=wins, draws=0, losses=losses, completed=games, scheduled=games,
                          score=score, completed_score=score, truncated=None)
            run.scores.record(f"shannon-hex{matchup['size']}", "Hex", {"size": matchup["size"]},
                              progress=0, steps=None, checkpoint=checkpoint, opponents={cnn: result},
                              protocol={"source": "author Shannon aggregates", "roles": ["maker", "breaker"],
                                        "opponent_checkpoint": report["checkpoints"][cnn]})
        if run.scores.enabled:
            path = a.checkpoint or (rainbow / CHECKPOINTS[gnn_arm])
            size = a.target_size or ARMS[gnn_arm][1]
            _, choose = native_selector(path, size)
            panel = run.scores.native_panel("Hex", {"size": size, "swap": False})
            run.scores.native_point(panel, f"hex{size}-author-released", lambda _: Player(choose),
                                    progress=0, steps=None, checkpoint=path,
                                    inference="released GraphSAGE Q on common native no-swap Hex")
    else:
        run.stage("graphdqn_training", lambda: gnn_train(run, source, rainbow, arm))
