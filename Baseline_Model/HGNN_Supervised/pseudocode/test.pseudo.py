"""MÃ GIẢ — thiết kế để hiện thực sau, chưa phải baseline chạy được.
Không tải model, không train hoặc sinh kết quả thực nghiệm khi import.
"""

def TODO(step, *args, **kwargs):
    raise NotImplementedError("MÃ GIẢ: cần hiện thực và kiểm chứng: " + step)


BASELINE_ID = 'HGNN_Supervised'

def test(frozen_checkpoint, game_descriptor, frozen_opponents, protocol):
    TODO("load đúng identity và khóa weights/optimizer; memory reset đúng track", frozen_checkpoint)
    TODO("kiểm track policy-only/native-search/matched-time có hợp lệ với HGNN_Supervised", protocol)
    schedule = TODO("nạp cùng opening/opponent/seed và hai ghế với mọi baseline", protocol)
    games = TODO("gọi common/evaluation.pseudo.py, giữ exception/truncation/illegal riêng", schedule)
    return TODO("xuất JSON/CSV với provenance, không bịa metric khi chưa có đủ games", games)
