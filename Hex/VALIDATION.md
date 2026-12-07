# Xác minh Hex — 2026-11-09

## Luật độc lập với dữ liệu

Oracle dùng game Hex chính thức trong Ludii1.3.14 của dự án, Standard / Swap On. Đã đối chiếu adjacency từng cell qua topology Ludii, ánh xạ diamond sang row-major, quân, người đến lượt, toàn bộ tập nước hợp lệ, kết thúc và người thắng. Các ván chẵn chủ động chọn swap, ván còn lại chọn ngẫu nhiên với seed1729.

| Bàn | Ván hoàn tất | Lần kiểm vị trí | Ván swap |
|---|---:|---:|---:|
|3×3 |30 |270 |16 |
|13×13 |12 |1.876 |6 |

Không có sai khác. Ranking Ludii theo màu được đổi sang danh tính người khi đã swap. Kiểm tra này là đối chiếu các trajectory và toàn topology, không phải chứng minh vét cạn mọi thế13×13. Test riêng duyệt hết các state có thể tới trên bàn2×2 để kiểm không có hòa/bế tắc chưa kết nối.

## Dữ liệu

- Đã kiểm SHA256 các file tải gốc, không chạy mã nguồn JavaScript/Python đã tải.
- Replay toàn bộ **10.985** ván Wolve: mọi nước hợp lệ, không tiếp tục sau thắng, tất cả kết thúc với người vừa đi có kết nối. Nguồn là engine Wolve theo README NeuroHex, không phải người.
-500 puzzle +4 tutorial Seymour được xét. Chỉ2 đề có bàn đầy đủ, bốn cạnh đích toàn phần và không có kết nối ảo. Nhánh được nguồn đánh dấu thành công ngắn nhất dài3 và7 ply; cả hai cũng kết thúc bằng kết nối thắng thật của bên giải.498 puzzle còn lại và4 tutorial bị loại có lý do; không biến sơ đồ cắt bàn thành bàn chuẩn.
- Mẫu64 ván/2 puzzle:111 segments,533 hàng; train416, validation52, test65. Puzzle cho2/4/0 hàng tương ứng.19 segment khai cuộc bị loại vì vị trí trùng split trước. Lọc theo toàn segment giữ nguyên độ dài3/7 ply; prefix và quyền swap giữ nguyên. Loader kiểm tra lại source group, split, độ dài và trùng vị trí khi đọc toàn bộ.
- Không tải được ván người qua endpoint Little Golem đã thử: HTTP410 và lỗi lấy ván của HexWorld mirror được ghi trong manifest. Không suy ra rằng không còn nguồn ván người nào khác.

## Pipeline

**14 test Hex đạt**, gồm geometry/coordinate, swap, kết nối/terminal, duyệt bàn2×2, padding/action mask, candidate permutation, backward, puzzle thật, toàn corpus, hash lock, teacher budget, supervised, checkpoint transactional, SAC/replay/resume, ESP và report. Test ESP/report dùng ván3×3 thật để nhanh, không dùng kết quả thắng giả. Test SAC kiểm critic và actor sau warmup, đồng thời từ chối đưa ván cắt vào replay.

**153 test hồi quy đạt**: lõi4, Chess40, Xiangqi14, Go18, Checker16, Agon14, Shogi17, WatermelonChess10, MuTorere11, Data9. Tổng **167 test đạt**.

Các lượt chạy riêng ngoài unit test:

1. `Data.train`:2 epoch, hidden16, tối đa2 hàng/kind/split; có backward, chọn/load checkpoint theo validation và đọc test cuối.
2. `Hex.report_pipeline`:2 epoch supervised trên toàn533 hàng đã chuẩn bị, hidden64; ván self-play13×13 hoàn chỉnh162 ply;10 cập nhật SAC critic, save actor/learner/replay/report. Lượt ngắn này chưa qua warmup32 để cập nhật actor bằng SAC; không tuyên bố actor đã cải thiện do RL. Test actor sau warmup được xác minh riêng.
3. ESP thật với hidden64,4 cộng tác viên, một thế hệ gồm12 ván13×13 hoàn chỉnh. Mỗi cộng tác viên có3 ván P1 và3 ván P2; lưu và kiểm checkpoint thế hệ1. Fitness chỉ dùng validation.
4. Notebook được kiểm schema và thực thi cả5 cell code, gồm SVG, data, supervised, self-play/SAC và cả nhánh ESP tùy chọn. Bản nguồn để `RUN_ESP=False` cho chạy nhanh; bản xác minh bật True. Bản đã chạy lưu ngoài repository trong AI-Work.

Đây là xác minh tính đúng và đường chạy, không phải benchmark sức cờ. Test hiện không có puzzle; mẫu Wolve theo thứ tự nguồn, chưa đại diện toàn bộ phân phối Hex/người chơi. Cần thêm puzzle chuẩn và corpus người trước khi đánh giá các mục tiêu đó.

## Artifact và môi trường

Model/log: `/LOCAL_HOME/Downloads/AI-Work/outputs/hex-validation/`, gồm `report/`, `corpus-smoke/`, `population.pt`, `population-metrics.json`, `ludii-3.json`, `ludii-13.json`, `hex-tests.log`, `regression/`, `pipeline.executed.ipynb`. Notebook demo lưu thêm tại `AI-Work/outputs/hex-notebook/`.

Tái sử dụng `AI-Work/work/xiangqi-venv`; không cài thêm dependency toàn cục. Test tạm ở `AI-Work/work/hex-tests`, JVM tmp/home ở `AI-Work/work/hex-java`, IPython cache ở `AI-Work/cache/ipython`. Một số test Chess cũ tự tạo/xóa thư mục tạm bên trong Chess như thiết kế sẵn.
