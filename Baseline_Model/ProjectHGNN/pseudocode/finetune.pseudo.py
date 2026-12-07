"""MÃ GIẢ — thiết kế để hiện thực sau, chưa phải baseline chạy được.
Không tải model, không train hoặc sinh kết quả thực nghiệm khi import.
"""

def TODO(step, *args, **kwargs):
    raise NotImplementedError("MÃ GIẢ: cần hiện thực và kiểm chứng: " + step)


BASELINE_ID = 'ProjectHGNN'

def finetune(source_checkpoint, target_game, target_budget, adaptation_mode, protocol):
    TODO("xác minh checksum/source game/target schema và tính chi phí nguồn", source_checkpoint)
    TODO("khóa target test và kiểm mapping không dùng target test labels", target_game)
    if adaptation_mode == "native_method":
        result = TODO("tiếp tục ProjectHGNN theo native objective; ghi rõ resume/reset optimizer", source_checkpoint, target_budget)
    elif adaptation_mode == "our_pipeline":
        result = TODO("tạo nhánh adapted ProjectHGNN + our_pipeline; chỉ khi policy/value/discrete API tương thích; KHÔNG gọi là phương pháp gốc", source_checkpoint, target_budget)
    else:
        raise ValueError("Phải khai báo native_method hoặc our_pipeline; phương pháp không hỗ trợ thì chặn")
    TODO("target curves cùng milestones với scratch; source score trước/sau và chi phí tổng", result, protocol)
    return result
