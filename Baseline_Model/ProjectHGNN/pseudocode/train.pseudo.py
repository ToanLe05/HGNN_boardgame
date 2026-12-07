"""MÃ GIẢ — thiết kế để hiện thực sau, chưa phải baseline chạy được.
Không tải model, không train hoặc sinh kết quả thực nghiệm khi import.
"""

def TODO(step, *args, **kwargs):
    raise NotImplementedError("MÃ GIẢ: cần hiện thực và kiểm chứng: " + step)


BASELINE_ID = 'ProjectHGNN'

def train_from_scratch(spec, environment, data_split, budget, seed):
    # Giữ: kiến trúc HGNN dự án và cấu hình phiên bản đã khóa.
    TODO("preflight + split audit + native reproduction check; chặn nếu không áp dụng train", spec)
    TODO("seed toàn bộ runtime, khởi tạo mới và ghi manifest; không nạp paper weights ngầm", seed)
    result = TODO('Gắn candidate policy/value head cùng contract; chạy bốn pipeline supervised, supervised+SAC, supervised+EA, supervised+SAC+EA; tuning riêng cùng ngân sách.', spec, environment, data_split, budget)
    TODO("ghi ngân sách SFT/teacher/search/self-play/population evaluation/optimizer thực tế và overrun", result)
    return TODO("chọn checkpoint bằng validation, không bằng held-out test", result)
