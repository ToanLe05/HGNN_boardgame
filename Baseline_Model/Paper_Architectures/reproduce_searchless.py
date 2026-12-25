"""Run the released Searchless Chess predictor or its offline training recipe."""

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from math import isfinite
from pathlib import Path
from types import ModuleType, SimpleNamespace
from importlib.util import find_spec
import shutil
from unittest.mock import patch
import io
import sys

from .reproduction_cli import PrerequisiteError, UnsupportedRules, digest, download, execute_in, extract_once, write_json
from .reproduction_scores import Player

GCS = "https://storage.googleapis.com/searchless_chess"
ARCHITECTURE = {"9M": (8, 256), "136M": (8, 1024), "270M": (16, 1024)}
HASH_9M = "e7a62f07c14819ec77433f108d3490599cdf097a49afe64f1be3973d19c34eed"
PUZZLES_HASH = "099d54e681a07b9e82b4462aaf5436a6e833edc6f56b92ea7c2d2413f7efbe48"


@contextmanager
def imports(source, *, inference, record):
    """Allow the author's namespace package to keep its absolute imports."""
    package = ModuleType("searchless_chess")
    package.__path__ = [str(source)]
    mods = {package.__name__: package}
    if inference and find_spec("grain") is None:
        grain = ModuleType("grain")
        grain.python = SimpleNamespace(DataLoader=object, PyGrainDatasetIterator=object)
        mods["grain"] = grain
    if inference and find_spec("apache_beam") is None:
        class UnavailableCoder:
            def __init__(self, *args):
                pass

            def decode(self, data):
                raise PrerequisiteError("Install Apache Beam for ChessBench training")

        beam = ModuleType("apache_beam")
        beam.coders = SimpleNamespace(StrUtf8Coder=UnavailableCoder, FloatCoder=UnavailableCoder,
                                     BigIntegerCoder=UnavailableCoder, TupleCoder=UnavailableCoder)
        mods["apache_beam"] = beam
    sys.modules.update(mods)
    if len(mods) > 1:
        record("Inference-only imports skip the optional Bagz/Grain/Beam data-loading dependencies.")
    try:
        yield
    finally:
        for name, init in mods.items():
            if sys.modules.get(name) is init:
                del sys.modules[name]


def predictor(size):
    from searchless_chess.src import transformer, tokenizer, utils

    layers, width = ARCHITECTURE[size]
    return transformer.TransformerConfig(
        vocab_size=utils.NUM_ACTIONS, output_size=128, pos_encodings=transformer.PositionalEncodings.LEARNED,
        max_sequence_length=tokenizer.SEQUENCE_LENGTH + 2, num_heads=8, num_layers=layers, embedding_dim=width,
        apply_post_ln=True, apply_qk_layernorm=False, use_causal_mask=False,
    )


def checkpoint_for(run, size):
    if run.args.checkpoint:
        directory = run.args.checkpoint
        if (directory / '.paper-trained.json').is_file():
            return directory
        if (directory / size).is_dir():
            directory = directory / size
        if not (directory / "6400000" / "params").is_dir():
            raise PrerequisiteError(f"Expected the released {size}/6400000/params under --checkpoint")
        return directory
    sha = HASH_9M if size == "9M" else None
    asset = download(f"{GCS}/checkpoints/{size}.zip", run.cache / f"searchless_{size}.zip", checksum=sha,
                     max_bytes=4 * 1024 * 1024 * 1024)
    root = run.cache / f"searchless_weights_{size}"
    if not (root / size / "6400000" / "params").is_dir():
        extract_once(asset, root)
    directory = root / size
    if not (directory / "6400000" / "params").is_dir():
        raise PrerequisiteError(f"Checkpoint layout changed in {asset}")
    run.data["checkpoint_archive_sha256"] = digest(asset)
    return directory


def load_engine(run, size, checkpoint=None, params=None):
    import jax
    import numpy as np
    import orbax.checkpoint as ocp
    from searchless_chess.src import training_utils, transformer, utils
    from searchless_chess.src.engines import neural_engines

    device = run.args.device.split(":")[0]
    if device not in ("cpu", "cuda", "gpu"):
        raise PrerequisiteError("Use --device cpu or cuda")
    with jax.default_device(jax.devices("gpu" if device != "cpu" else "cpu")[0]):
        model = transformer.build_transformer_predictor(predictor(size))
        if checkpoint is not None:
            if (checkpoint / ".paper-trained.json").is_file():
                import json

                info = json.loads((checkpoint / ".paper-trained.json").read_text(encoding="utf-8"))
                if info["size"] != size:
                    raise PrerequisiteError("The checkpoint requires --case " + info["size"])
                with ocp.StandardCheckpointer() as checkpointer:
                    params = checkpointer.restore(checkpoint / "params")
                run.data["trained_checkpoint"] = {"path": str(checkpoint), **info}
            else:
                params = training_utils.load_parameters(
                    model.initial_params(rng=jax.random.PRNGKey(1), targets=np.ones((1, 1), dtype=np.uint32)),
                    step=6_400_000, checkpoint_dir=str(checkpoint),
                )
                run.data.update(author_checkpoint_step=6_400_000, checkpoint_directory=str(checkpoint))
        run.data["model_parameters"] = sum(array.size for array in jax.tree_util.tree_leaves(params))
        _, values = utils.get_uniform_buckets_edges_values(128)
        return neural_engines.ActionValueEngine(values, neural_engines.wrap_predict_fn(model, params, 1))


def native_puzzle(row, engine):
    import chess
    import chess.pgn
    from Chess.environment import ChessEnvironment

    game = chess.pgn.read_game(io.StringIO(row["PGN"]))
    if game is None or game.errors:
        raise ValueError("Invalid ChessBench puzzle PGN")
    env = ChessEnvironment(game.end().board())
    applied = 0
    for index, expected in enumerate(row["Moves"].split()):
        move = chess.Move.from_uci(expected)
        if index % 2:
            prediction = engine.play(board=env.board.copy(stack=True))
            if prediction != move:
                env.step(prediction, return_observation=False)
                return env.board.is_checkmate(), applied + 1
        env.step(move, return_observation=False)
        applied += 1
    return True, applied


def puzzles(run, size, params=None):
    import pandas as pd
    from searchless_chess.src import puzzles as author

    directory = checkpoint_for(run, size) if params is None else None
    engine = load_engine(run, size, checkpoint=directory, params=params)
    file = run.args.dataset
    if file is not None and file.is_dir():
        file = file / "puzzles.csv"
    if file is None or (not file.is_file() and run.args.dataset.is_dir()):
        file = download(f"{GCS}/data/puzzles.csv", run.cache / "searchless_puzzles.csv", checksum=PUZZLES_HASH)
    run.data["puzzle_parameters"] = "retrained" if params is not None else "checkpoint"
    total = (run.args.limit or 8) if run.smoke else 10000
    frame = pd.read_csv(file, nrows=total)
    if len(frame) != total:
        raise PrerequisiteError(f"Only {len(frame)} puzzles present; expected {total}")
    rows = []
    for puzzle_id, row in frame.iterrows():
        if run.mode == "project":
            correct, applied = native_puzzle(row, engine)
        else:
            correct, applied = author.evaluate_puzzle_from_pandas_row(row, engine), None
        rows.append({"id": int(puzzle_id), "rating": int(row["Rating"]), "correct": bool(correct),
                     "native_actions_applied": applied})
    result = {"puzzles": len(rows), "solved": sum(row["correct"] for row in rows), "items": rows,
              "puzzle_file_sha256": digest(file)}
    write_json(run.output / "puzzles.json", result)
    return result


def hl_gauss_targets(values, bins):
    """Integrate the truncated normal on each of the K value intervals."""
    import jax.numpy as jnp
    from jax.scipy.special import ndtr

    edges = jnp.linspace(0, 1, bins + 1)
    cdf = ndtr((edges - values[..., None]) / (0.75 / bins))
    return jnp.diff(cdf, axis=-1) / (cdf[..., -1:] - cdf[..., :1])


def action_value_loss(predictor):
    import jax
    import jax.numpy as jnp

    def loss(params, sequences, mask):
        # The last slot transports the raw Stockfish float; the model's
        # right-shifted action-value context uses only the preceding tokens.
        values = jax.lax.bitcast_convert_type(sequences[:, -1], jnp.float32)
        tokens = sequences.at[:, -1].set(0)
        log_prob = predictor.predict(params=params, targets=tokens, rng=None)[:, -1]
        per_example = -(hl_gauss_targets(values, log_prob.shape[-1]) * log_prob).sum(axis=-1)
        keep = ~mask[:, -1]
        return (per_example * keep).sum() / jnp.maximum(keep.sum(), 1)

    return loss


def offline_fit(run, size):
    import numpy as np
    import orbax.checkpoint as ocp
    from searchless_chess.src import bagz, config, constants, data_loader, metrics_evaluator, training
    from searchless_chess.src import training_utils, transformer

    data = run.args.dataset
    original = bagz.BagDataSource
    source = data / "train" / "action_value_data.bag"
    test = data / "test" / "action_value_data.bag"
    if not test.is_file():
        raise PrerequisiteError("Missing published test/action_value_data.bag")
    if not source.is_file():
        if len(list(source.parent.glob("action_value-*-of-02148_data.bag"))) != 2148:
            raise PrerequisiteError("Supply all 2,148 action-value shards or a consolidated Bagz")
        source = source.with_name("action_value@2148_data.bag")

    class RawActionValue(data_loader.ConvertActionValueDataToSequence):
        def map(self, element):
            fen, move, value = constants.CODERS["action_value"].decode(element)
            packed = np.asarray([value], dtype=np.float32).view(np.int32)
            tokens = np.concatenate((data_loader._process_fen(fen), data_loader._process_move(move), packed))
            return tokens, self._loss_mask

    def open_published(_filename):
        return original(str(source))

    updates = 2 if run.smoke else 10_000_000
    training_cfg = config.TrainConfig(
        data=config.DataConfig(batch_size=8 if run.smoke else 4096, shuffle=True, worker_count=0,
                               num_return_buckets=128, policy="action_value", split="train", seed=run.args.seed),
        learning_rate=1e-4, num_steps=updates - 1,
        ckpt_frequency=None if run.smoke else 1000, save_frequency=None if run.smoke else 100000,
        log_frequency=1000,
    )
    transformer_cfg = replace(predictor(size), seed=run.args.seed)
    run.difference("Uses the paper HL-Gauss target with raw Stockfish values and the public Adam loop. The released Grain sampler and gradient clipping replace undisclosed distributed-training details.")
    run.data.update(source_data=str(data), loss="HL-Gauss, 128 bins, sigma=0.75/128")
    work = run.output / "training_work" / "src"
    work.mkdir(parents=True)
    with execute_in(work), patch.object(bagz, "BagDataSource", open_published), patch.object(
            training_utils, "make_loss_fn", action_value_loss), patch.dict(
            data_loader._TRANSFORMATION_BY_POLICY, {"action_value": RawActionValue}):
        params = training.train(training_cfg, transformer_cfg, data_loader.build_data_loader)

    checkpoint = run.output / "trained_action_value"
    checkpoint.mkdir()
    with ocp.StandardCheckpointer() as checkpointer:
        checkpointer.save(checkpoint / "params", params)
        checkpointer.wait_until_finished()
    write_json(checkpoint / ".paper-trained.json", {"size": size, "updates": updates})
    evaluator = metrics_evaluator.ActionValueChessStaticMetricsEvaluator(
        predictor=transformer.build_transformer_predictor(transformer_cfg),
        num_return_buckets=128, dataset_path=str(test), batch_size=32,
        num_eval_data=8 if run.smoke else None,
    )
    metrics = evaluator.step(params=params, step=updates)
    report = {key: float(value) if isfinite(float(value)) else None for key, value in metrics.items()}
    report.update(checkpoint=str(checkpoint), updates=updates,
                  heldout="8 labelled positions" if run.smoke else "all valid FENs in the published test Bagz")
    write_json(run.output / "holdout.json", report)
    return params, report


def tournament(run, size, params=None):
    """Use the paper's public league with equivalent native chess stepping."""
    checkout = run.args.checkout
    if not checkout:
        raise PrerequisiteError("Supply --checkout with the original engines, ECO PGN and author checkpoints")
    necessary = ["data/eco_openings.pgn", "Stockfish/src/stockfish", "lc0/build/release/lc0",
                 "lc0/build/release/768x15x24h-t82-swa-7464000.pb"]
    necessary += [f"checkpoints/{m}/6400000/params" for m in ARCHITECTURE]
    missing = [entry for entry in necessary if not (checkout / entry).exists()]
    if missing:
        raise PrerequisiteError("Original league assets missing: " + ", ".join(missing))
    if (checkout / "data/tournament_games.pgn").exists():
        raise PrerequisiteError("Choose a fresh tournament checkout to preserve its previous PGN")
    if not (checkout / "src").is_dir():
        raise PrerequisiteError("The configured checkout has no src working directory")
    from absl import flags
    import chess
    import chess.pgn

    with execute_in(checkout / "src"), ExitStack() as patches:
        from searchless_chess.src import tournament as author
        flags.FLAGS(["tournament", f"--num_games={run.args.limit or (2 if run.smoke else 200)}"])
        if params is not None or run.args.checkpoint:
            checkpoint = checkpoint_for(run, size) if params is None else None
            engine = load_engine(run, size, checkpoint=checkpoint, params=params)
            patches.enter_context(patch.dict(author.constants.ENGINE_BUILDERS, {size: lambda: engine}))
        if run.mode == "project":
            from Chess.environment import ChessEnvironment

            def play(engines, engines_names, white_name, initial_board=None):
                env = ChessEnvironment(initial_board)
                board = env.board
                white_index = engines_names.index(white_name)
                adjudicated = None
                while env.outcome() is None and not board.can_claim_fifty_moves() and not board.is_repetition():
                    player = white_index if board.turn else 1 - white_index
                    env.step(engines[player].play(board.copy(stack=True)), return_observation=False)
                    if env.outcome() is not None:
                        break
                    score = author._EVAL_STOCKFISH_ENGINE.analyse(board)["score"].relative
                    if score.is_mate() or abs(score.score()) > author._MIN_SCORE_TO_STOP:
                        favorable = score.mate() > 0 if score.is_mate() else score.score() > 0
                        adjudicated = "1-0" if board.turn == favorable else "0-1"
                        break
                pgn = chess.pgn.Game.from_board(board)
                pgn.headers["White"], pgn.headers["Black"] = white_name, engines_names[1 - white_index]
                pgn.headers["Result"] = adjudicated or board.result(claim_draw=True)
                pgn.headers["Termination"] = "paper protocol"
                return pgn

            patches.enter_context(patch.object(author, "_play_game", play))
        author.main(["tournament"])
    pgn_path = checkout / "data/tournament_games.pgn"
    shutil.copyfile(pgn_path, run.output / "tournament.pgn")
    if run.args.aux:
        run.command("bayeselo", [run.args.aux], cwd=run.output, stdin="readpgn tournament.pgn\nelo\nmm\nexactdist\nratings\nx\n")
    return {"pgn": "tournament.pgn", "sha256": digest(pgn_path)}


def reproduce(run):
    a = run.args
    if a.game not in (None, "Chess"):
        raise UnsupportedRules("Searchless Chess requires standard Chess")
    size = a.case or ("9M" if run.smoke else "270M")
    if size not in ARCHITECTURE or a.stage not in ("all", "train", "puzzles", "tournament"):
        raise PrerequisiteError("Use --case 9M/136M/270M and --stage all/train/puzzles/tournament")
    source = run.source()
    run.data["native_referee"] = "Chess/environment.py via python-chess" if run.mode == "project" else None
    stages = (("puzzles",) if run.smoke else ("train", "puzzles", "tournament")) if a.stage == "all" else (a.stage,)
    if a.command == "prepare":
        run.stage("released_source", lambda: {"source": str(source), "stages": stages})
        return
    if run.smoke:
        run.difference("Reduced CPU validation with the released action-value checkpoint; tournament Elo and full ChessBench fit are separate stages.")
    def fit():
        nonlocal params
        params, detail = offline_fit(run, size)
        return detail

    params = None
    for stage in stages:
        if stage == "train" and (not a.dataset or not (a.dataset / "train").is_dir()
                                 or not (a.dataset / "test").is_dir()):
            raise PrerequisiteError("Supply the published ChessBench root containing train/ and test/ via --dataset")
        with imports(source, inference=stage != "train", record=run.difference):
            if stage == "train":
                run.stage("chessbench_fit", fit)
            elif stage == "puzzles":
                run.stage("puzzle_accuracy", lambda: puzzles(run, size, params=params))
            else:
                run.stage("tournament", lambda: tournament(run, size, params=params))

    run.scores.note("ChessBench fits on offline samples. Puzzle plies and optimizer steps are not online training moves.")
    if run.scores.enabled:
        panel = run.scores.native_panel("Chess", {})
        with imports(source, inference=True, record=run.difference):
            checkpoint = checkpoint_for(run, size) if params is None else None
            engine = load_engine(run, size, checkpoint=checkpoint, params=params)
            run.scores.native_point(panel, f"Chess-{size}",
                                    lambda _: Player(lambda board, _history, _legal: engine.play(
                                        board=board.copy(stack=True)).uci()),
                                    progress=0, steps=None,
                                    checkpoint=checkpoint or run.data["stages"]["chessbench_fit"]["detail"]["checkpoint"],
                                    inference="Searchless action-value engine on python-chess")
