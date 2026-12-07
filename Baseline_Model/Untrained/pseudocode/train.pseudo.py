"""MÃ GIẢ — thiết kế để hiện thực sau, chưa phải baseline chạy được.
Không tải model, không train hoặc sinh kết quả thực nghiệm khi import.
"""

def TODO(step, *args, **kwargs):
    raise NotImplementedError("MÃ GIẢ: cần hiện thực và kiểm chứng: " + step)


BASELINE_ID = 'Untrained'

def train_from_scratch(spec, environment, data_split, budget, seed):
    # Giữ: kiến trúc/chính sách khởi tạo ngẫu nhiên đóng băng.
    TODO("preflight + split audit + native reproduction check; chặn nếu không áp dụng train", spec)
    TODO("seed toàn bộ runtime, khởi tạo mới và ghi manifest; không nạp paper weights ngầm", seed)
    result = TODO('Không train trong frozen track. Nếu có train/fine-tune phải tạo nhánh mới có provenance riêng.', spec, environment, data_split, budget)
    TODO("ghi ngân sách SFT/teacher/search/self-play/population evaluation/optimizer thực tế và overrun", result)
    return TODO("chọn checkpoint bằng validation, không bằng held-out test", result)
