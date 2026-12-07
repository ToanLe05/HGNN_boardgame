"""Legacy fresh-episode REINFORCE simulator; replay training uses rl_experiment."""
import math
import itertools
import os
import random
import chess
import chess.engine
from .actions import PROMOTION_NAMES, CLAIM_DRAW
from .environment import ChessEnvironment
from .checkpoints import save_checkpoint
from .policy import select_hgnn_move
from hgnn_boardgame.training import train_after_game
from .ludii_moves import (get_valid_ludii_moves, inspect_promotion_moves,
                          inspect_ludii_promotion, find_ludii_promotion_move)

def play_one_game(
    session,
    runtime,
    train=True,
    verbose=True,
    stockfish_depth=None,
    temperature=None,
    max_plies=None,
    agent_color=None
):
    """
    Chơi một ván Chess, agent_color chọn màu HGNN.
    Nếu bỏ qua, màu luân phiên theo số ván đã học.

    train=True:
        Huấn luyện on-policy sau ván kết thúc hợp lệ; không cắt theo max_plies.
        Muốn replay, dùng rl_experiment (discrete SAC).

    Trả về:
        dict chứa kết quả, các nước đi, reward và metrics.
    """
    agent_color = (chess.BLACK if session.completed_games % 2 == 0 else chess.WHITE) if agent_color is None else agent_color
    game, Context, Trial = runtime.game, runtime.Context, runtime.Trial

    depth = (
        session.config.stockfish_depth
        if stockfish_depth is None else stockfish_depth
    )
    tau = (
        session.config.temperature
        if temperature is None else temperature
    )
    limit = (
        session.config.max_plies
        if max_plies is None else max_plies
    )

    # 1. KHỞI TẠO VÁN MỚI
    trial = Trial(game)
    context = Context(game, trial)
    game.start(context)

    environment = ChessEnvironment()
    board = environment.board
    episode_memory = []
    move_history = []

    teacher = None
    error_message = None
    termination_reason = None
    metrics = None
    final_reward = None

    if verbose:
        print("\n" + "=" * 55)
        print(f"NEW GAME: HGNN ({'WHITE' if agent_color else 'BLACK'}) vs STOCKFISH")
        print("=" * 55)

    # 2. BẮT ĐẦU VÁN
    try:
        teacher = chess.engine.SimpleEngine.popen_uci(
            session.config.stockfish_path
        )
        teacher.configure({
            "Hash": 512,
            "Threads": max(1, min(8, (os.cpu_count() or 2)-2)),
            "Skill Level": 20,
            "UCI_LimitStrength": False
        })

        for ply in (itertools.count(1) if train or max_plies is None else range(1, limit + 1)):

            # Kiểm tra đồng bộ trạng thái cơ bản
            if context.trial().over() != board.is_game_over(
                claim_draw=False
            ):
                raise RuntimeError(
                    "Ludii và python-chess không đồng bộ "
                    "về trạng thái kết thúc ván."
                )

            if board.is_game_over(claim_draw=False):
                termination_reason = "game_over"
                break

            mover = context.state().mover()

            expected_mover = (
                1 if board.turn == chess.WHITE else 2
            )

            if mover != expected_mover:
                raise RuntimeError(
                    f"Sai lượt đi: Ludii={mover}, "
                    f"python-chess={expected_mover}"
                )

            valid_moves = get_valid_ludii_moves(
                game, context, board
            )

            if not valid_moves:
                raise RuntimeError(
                    f"Không ánh xạ được nước hợp lệ ở ply {ply}"
                )

            # Chặn trường hợp hai engine có tập nước khác nhau
            ludii_uci_set = {
                item["uci"] for item in valid_moves
            }
            supported_chess_moves = list(board.legal_moves)

            chess_uci_set = {
                move.uci()
                for move in supported_chess_moves
            }
            if ludii_uci_set != chess_uci_set:
                missing = chess_uci_set - ludii_uci_set
            
                if any(len(uci) == 5 for uci in missing):
                    inspect_promotion_moves(game, board, context)

                extra = ludii_uci_set - chess_uci_set

                if any(len(uci) == 5 for uci in missing):
                    inspect_ludii_promotion(game, context, board, Context)
                raise RuntimeError(
                    "Ánh xạ Ludii/UCI chưa đầy đủ. "
                    f"Missing={sorted(missing)[:10]}, "
                    f"Extra={sorted(extra)[:10]}"
                )

            # 3. STOCKFISH CHỌN NƯỚC
            if board.turn != agent_color:

                # Phân tích trực tiếp từ vị trí hiện tại
                # thay vì chạy analyse cho từng nước thử
                info = teacher.analyse(
                    board,
                    chess.engine.Limit(depth=depth),
                    multipv=1,
                    root_moves=[
                        item["chess_move"]
                        for item in valid_moves
                    ]
                    # Full-strength best move; no random MultiPV weakening.
                )

                # Random giữa các ứng viên trong MultiPV
                # Lưu ý: đây là top-k, không nhất thiết đồng điểm
                engine_candidates = [
                    x["pv"][0]
                    for x in info
                    if x.get("pv")
                ]

                if not engine_candidates:
                    raise RuntimeError(
                        "Stockfish không trả về nước đi."
                    )

                chosen_chess_move = random.choice(
                    engine_candidates
                )
                chosen_uci = chosen_chess_move.uci()

                selected = next(
                    (
                        item for item in valid_moves
                        if item["uci"] == chosen_uci
                    ),
                    None
                )

                if selected is None:
                    raise RuntimeError(
                        f"Stockfish chọn {chosen_uci} "
                        "nhưng không tìm thấy trong Ludii."
                    )

                selected_ludii_move = selected["ludii_move"]

                # Score của nước được chọn, từ góc nhìn Trắng
                selected_info = next(
                    x for x in info
                    if x.get("pv")
                    and x["pv"][0] == chosen_chess_move
                )

                score_obj = selected_info["score"].white()

                score = score_obj.score(
                    mate_score=100000
                )

                score_normalized = math.tanh(
                    score / 400.0
                )

                if verbose:
                    print(
                        f"Ply {ply:3d} | Stockfish {'BLACK' if agent_color else 'WHITE'} "
                        f"| {chosen_uci:5s} "
                        f"| Eval: {score_normalized:+.3f}"
                    )

            # 4. HGNN CHỌN NƯỚC
            else:

                decision = select_hgnn_move(
                    session,
                    board,
                    valid_moves,
                    temperature=tau,
                    training=train
                )

                selected = decision["move"]

                episode_memory.append({
                    "state": decision["state"],
                    "H": decision["H"],
                    "candidates": decision["candidates"],
                    "policy_mask": decision["policy_mask"],
                    "policy_version": decision["policy_version"],
                    "temperature": decision["temperature"],
                    "action": decision["action"],
                    "legal_actions": decision["legal_actions"]
                })

                if selected["chess_move"] == CLAIM_DRAW:
                    environment.step(CLAIM_DRAW)
                    termination_reason = "policy_claim_draw"
                    if verbose:
                        print(f"Ply {ply:3d} | HGNN {'WHITE' if agent_color else 'BLACK'} | CLAIM DRAW | V: {decision['value']:+.3f}")
                    break
                selected_ludii_move = selected["ludii_move"]
                chosen_chess_move = selected["chess_move"]
                chosen_uci = selected["uci"]

                if verbose:
                    print(
                        f"Ply {ply:3d} | HGNN {'WHITE' if agent_color else 'BLACK'} "
                        f"| {chosen_uci:5s} "
                        f"| P: {decision['probability']:.2%} "
                        f"| V: {decision['value']:+.3f}"
                    )

            # 5. THỰC HIỆN NƯỚC ĐI
            # Thực hiện bước di chuyển trong Ludii
            game.apply(context, selected_ludii_move)
            
            # Nếu phong cấp, Ludii yêu cầu hành động thứ hai
            if selected["is_promotion"]:
            
                promotion_move = find_ludii_promotion_move(
                    game,
                    context,
                    piece_name=PROMOTION_NAMES[chosen_chess_move.promotion]
                )
            
                if verbose:
                    print(
                        f"  LUDII PROMOTION: "
                        f"{str(promotion_move)}"
                    )
            
                # Hoàn tất phong cấp trong Ludii
                game.apply(context, promotion_move)
            
            # Trong python-chess, toàn bộ phong cấp
            # được biểu diễn bằng một nước đi duy nhất
            environment.step(chosen_chess_move)
            
            move_history.append(chosen_uci)
            
            # Kiểm tra lượt chơi đã đồng bộ sau toàn bộ hành động
            if not board.is_game_over(claim_draw=False):
                expected_mover = (
                    1 if board.turn == chess.WHITE else 2
                )
            
                actual_mover = context.state().mover()
            
                if actual_mover != expected_mover:
                    raise RuntimeError(
                        "Mất đồng bộ sau khi thực hiện nước đi. "
                        f"UCI={chosen_uci}, "
                        f"Ludii mover={actual_mover}, "
                        f"Expected={expected_mover}"
                    )


        else:
            termination_reason = "max_plies"

        # 6. XÁC ĐỊNH KẾT QUẢ
        outcome = environment.outcome()

        # Kiểm tra trạng thái kết thúc lần cuối
        if not environment.claimed_draw and context.trial().over() != (outcome is not None):
            raise RuntimeError(
                "Hai engine không đồng bộ khi kết thúc."
            )

        if outcome is None:
            result = "INCOMPLETE"
            final_reward = None

        elif outcome.winner == chess.BLACK:
            result = "BLACK_WIN"
            final_reward = 1.0 if agent_color == chess.BLACK else -1.0

        elif outcome.winner == chess.WHITE:
            result = "WHITE_WIN"
            final_reward = 1.0 if agent_color == chess.WHITE else -1.0

        else:
            result = "DRAW"
            final_reward = 0.0

        if outcome is not None:
            termination_reason = outcome.termination.name

        if train and outcome is not None:
            session.config.record_game_length(len(move_history))

        # 7. HUẤN LUYỆN
        if (
            train
            and final_reward is not None
            and len(episode_memory) > 0
        ):
            metrics = train_after_game(
                session,
                episode_memory,
                final_reward
            )

            if metrics is not None:
                session.completed_games += 1

                # Lưu checkpoint sau mỗi ván học thành công
                save_checkpoint(session)

                # Tạo snapshot định kỳ
                if (
                    session.completed_games %
                    session.config.checkpoint_interval == 0
                ):
                    snapshot_path = os.path.join(
                        session.config.checkpoint_dir,
                        f"hgnn_game_{session.completed_games:05d}.pt"
                    )

                    save_checkpoint(session, snapshot_path)

        elif train and verbose:
            print(
                "Không huấn luyện: ván chưa kết thúc "
                "hợp lệ hoặc không có kinh nghiệm."
            )

    except Exception as exc:
        error_message = f"{type(exc).__name__}: {exc}"
        result = "ERROR"
        final_reward = None
        termination_reason = "exception"

        print(f"\nGAME ERROR: {error_message}")

    finally:
        # 8. GIẢI PHÓNG STOCKFISH
        if teacher is not None:
            try:
                teacher.quit()
            except Exception:
                teacher.close()

    # 9. TRẢ VỀ THỐNG KÊ
    game_stats = {
        "result": result,
        "agent_color": "white" if agent_color else "black",
        "reward": final_reward,
        "num_plies": len(move_history),
        "num_hgnn_moves": len(episode_memory),
        "termination": termination_reason,
        "moves": move_history,
        "final_fen": board.fen(),
        "policy_claimed_draw": environment.claimed_draw,
        "metrics": metrics,
        "error": error_message
    }

    if verbose:
        print("\n" + "-" * 55)
        print("GAME SUMMARY")
        print(f"Result      : {result}")
        print(f"Reward      : {final_reward}")
        print(f"Total plies : {len(move_history)}")
        print(f"HGNN moves  : {len(episode_memory)}")
        print(f"Termination : {termination_reason}")
        print("-" * 55)

    return game_stats
