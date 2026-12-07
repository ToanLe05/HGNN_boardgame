# Xác minh runner nhiều môn — 2026-11-13

Phần dưới lưu hồ sơ ban đầu của runner15 môn. Sau khi thêm Qubic, registry có16 môn và toàn bộ284 test đạt; xem [xác minh Qubic](../Qubic/VALIDATION.md) và logs `AI-Work/outputs/qubic-validation` cho lần kiểm mới, gồm notebook hai variant và suite Qubic→Toono.

Hồ sơ kiểm tra lưu tại `/LOCAL_HOME/Downloads/AI-Work/outputs/boardgame-experiments/validation`. Môi trường CPU: Python 3.12 trong `AI-Work/work/xiangqi-venv`; không cài package toàn cục.

## Kết quả

- **270 test đạt**: 259 test hồi quy của lõi, dữ liệu và 15 adapter cũ; 11 test mới của runner. Log: `regression/results.json`, `regression/`, `tests.log`.
- **15/15 entry point** chạy `--dry-run` thành công: kiểm cấu hình, board native, số nước hợp lệ và shape của encoder. Kết quả: `entrypoint-dry-runs.json`.
- Một core dùng được với cả 15 encoder, không thay đổi trọng số khi chuyển game. Sau một nước đi ở mỗi game, encode trực tiếp board hiện tại khớp encode snapshot/replay về state, hypergraph, candidates và tên nước đi.
- Converter native giữ logits/value đến sai số số học; checkpoint sai schema bị từ chối. Đã kiểm freeze, giới hạn mutation, tái lập theo seed, parent pool/elitism, bảo toàn parent và phả hệ.
- SAC có cập nhật actor/critic thực, lưu/phục hồi optimizer, target, RNG và replay. Kiểm riêng các hệ số tau và Huber khác mặc định. Ván bị cắt không trở thành hòa hoặc replay có reward giả.
- Pipeline Toono chạy đủ supervised → đánh giá elite → self-play/SAC → crossover/mutation → đánh giá/lưu thế hệ mới → baseline test và xuất báo cáo.
- Notebook chung chạy đủ 5 code cell bằng kernel Python thực qua `nbclient`. Bản có output: `All_Games_Pipeline.executed.ipynb`; tóm tắt và đường dẫn output cuối: `notebook-checks.json`; stdout: `notebook-kernel.log`. Notebook nguồn giữ sạch output.
- Thí nghiệm Toono → MuTorere có bốn nhánh: same-game, zero-shot, fine-tune, scratch. Hai nhánh đánh giá thuần không cập nhật model; fine-tune và scratch có 1 epoch supervised cùng 1 actor/critic update. Hash zero-shot giữ nguyên, hash fine-tune đổi, cả ba nhánh target dùng cùng hash dữ liệu. Mọi checkpoint cuối đọc lại được với schema hiện tại.
- Báo cáo HTML, PNG/SVG được tạo; đã xem biểu đồ train và so sánh. Fixture 14 comparison kiểm phân trang trong `plot-pagination-check/` chỉ kiểm exporter, không phải kết quả huấn luyện.

## Dữ liệu và phạm vi

Preflight loader dữ liệu hiện có: sau audit native, lấy tối đa 1 row/split để thử đường load. Chess, Xiangqi, Go, Checker, Shogi, Hex, GameOfY, ScoreFour, Havannah, MiniHexchess mỗi môn lấy được 3 row; Bizingo và Toono mỗi môn 2 row, không có public test split. Agon, WatermelonChess, MuTorere có segments rỗng. Đây là số row thử load, không phải kích thước corpus đầy đủ.

Ví dụ notebook chọn `generate_teacher` cho corpus trống: MuTorere dùng dữ liệu sinh cục bộ, ghi rõ provenance, lưu riêng trong output và dùng cùng dữ liệu cho các nhánh so sánh. Toono dùng các segment engine có sẵn; không có public held-out test nên metric đó là N/A. Không sửa corpus để tạo benchmark giả.

Đây là **smoke test ngân sách nhỏ trên CPU**, không phải đã huấn luyện lớn toàn bộ 15 môn hoặc chứng minh transfer có lợi. GPU và cấu hình train dài chưa được xác minh. Kiểm thử tự động chứng minh luồng thực thi và các ràng buộc; số ván smoke không đủ kết luận về sức cờ. Người dùng chuyển `PRESET='full'`, chỉnh ngân sách, dữ liệu, baseline và nhiều seed cho thí nghiệm chính thức.


## Metric export completion — 14/11/2026

Kiểm thử lại trong `AI-Work/work/xiangqi-venv` (đã có dependency cho 16 game). Các kiểm tra gồm pipeline/suite nhỏ, MAE thiếu nhãn của 16 evaluator native, paired bootstrap, ngân sách transfer, nguồn/đích và xuất CSV/HTML/PNG. Không tái chạy đợt Qubic → Toono lịch sử hoặc ghi đè output cũ. Notebook chung đã kiểm tra cú pháp và giữ các bảng transfer/forgetting/all_tests khi gộp seed.

Sandbox hiện không ghi được cache Matplotlib đã cấu hình ở AI-Work; kiểm thử dùng cache tạm `/private/tmp/hgnn-metric-plots`; một lượt đầu Matplotlib tự tạo `/tmp/matplotlib-7iep42n1`. Không có cài đặt dependency mới hoặc thay đổi cache/app toàn cục.
