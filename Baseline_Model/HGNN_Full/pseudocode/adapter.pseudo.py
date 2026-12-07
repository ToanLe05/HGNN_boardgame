"""MÃ GIẢ — thiết kế để hiện thực sau, chưa phải baseline chạy được.
Không tải model, không train hoặc sinh kết quả thực nghiệm khi import.
"""

def TODO(step, *args, **kwargs):
    raise NotImplementedError("MÃ GIẢ: cần hiện thực và kiểm chứng: " + step)


BASELINE_ID = 'HGNN_Full'

def build_adapter(spec, game_descriptor, source_manifest):
    # Có checkpoint SFT fingerprint giống nhau; mutation variant phải được nêu trước khi xem test.
    TODO("pin và kiểm source/checkpoint/game/reproduction manifest", source_manifest)
    native = TODO("nạp runtime gốc của HGNN_Full; không sửa tracked source", spec)
    bridge = TODO('Dùng chính native encoder/actions của game, cùng feature schema và cùng HGNN.', native, game_descriptor)
    TODO("đối chiếu initial, random full games, tactical edge cases, history, swap/pass/promotion/drop/claim nếu áp dụng", bridge)
    return bridge

def select_action(agent, project_snapshot, legal_action_ids, inference_budget, context):
    native_state = TODO("project snapshot -> native tensor/history, không đưa thông tin tương lai", project_snapshot)
    prediction = TODO("chọn bằng native policy/search/engine của HGNN_Full; đo latency và search cost", agent, native_state, inference_budget, context)
    action = TODO("native action -> project action stable ID, kiểm legal set; không fallback im lặng", prediction)
    return action
