"""MÃ GIẢ — thiết kế để hiện thực sau, chưa phải baseline chạy được.
Không tải model, không train hoặc sinh kết quả thực nghiệm khi import.
"""

def TODO(step, *args, **kwargs):
    raise NotImplementedError("MÃ GIẢ: cần hiện thực và kiểm chứng: " + step)


BASELINE_ID = 'HGNNStandard'

def build_adapter(spec, game_descriptor, source_manifest):
    # Cần action head rời rạc, node mask, dimension audit; không dùng checkpoint node classification làm agent đã học chơi cờ.
    TODO("pin và kiểm source/checkpoint/game/reproduction manifest", source_manifest)
    native = TODO("nạp runtime gốc của HGNNStandard; không sửa tracked source", spec)
    bridge = TODO('Đọc cùng thông tin X/H/history/candidates hợp lệ; giữ thông tin quyền đặc biệt, lượt và global actions. Graph projection/pooling/padding phải có báo cáo.', native, game_descriptor)
    TODO("đối chiếu initial, random full games, tactical edge cases, history, swap/pass/promotion/drop/claim nếu áp dụng", bridge)
    return bridge

def select_action(agent, project_snapshot, legal_action_ids, inference_budget, context):
    native_state = TODO("project snapshot -> native tensor/history, không đưa thông tin tương lai", project_snapshot)
    prediction = TODO("chọn bằng native policy/search/engine của HGNNStandard; đo latency và search cost", agent, native_state, inference_budget, context)
    action = TODO("native action -> project action stable ID, kiểm legal set; không fallback im lặng", prediction)
    return action
