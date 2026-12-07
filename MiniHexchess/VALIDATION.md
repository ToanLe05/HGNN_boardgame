# Xác minh Mini Hexchess — 2026-11-10

## Engine và luật độc lập

Pin pyffish0.0.90 + variants.ini isomorphic từ official Fairy-Stockfish wiki. Cấu hình checkpoint lưu cả SHA256 INI. Bàn37 ô, setup18 quân,9 nước mở đầu được kiểm. Không Queens/castling/double-step; pawn promotions chỉ R/B/N, một complete ply.

Oracle dùng Mini Hexchess chính thức trong Ludii1.3.14. Mapping theo label cell của Ludii; so ownership và TOÀN tập move. Gộp hai action Ludii (pawn move, promote) thành1 UCI move.4 random games,476 vị trí có nước đi được đối chiếu,8 promotions, không khác biệt về movement. Một game kết thúc theo Python trong budget120 ply; các game khác là budget cắt của kiểm tra oracle, không tự gán hòa. Không tuyên bố đồng nhất draw protocol: Ludii counter reset khác cấu hình tự động100 halfmoves/no repetition được chọn cho training.

Metadata mô tả Ludii có lỗi cạnh5 dù board compiled37 ô; không sao chép lỗi đó. Một số trang thứ cấp ghi sai2 xe/tượng/mã; setup đã so compiled/game source chỉ một quân mỗi loại với5 tốt.

## Corpus thật

30 trang game Green Chess +30 read-only position responses,1006559 byte theo manifest; giữ listing riêng. Không đăng nhập, gửi tin nhắn hoặc thay trạng thái game. Không thực thi JS. Source URL/request/hash được giữ.

22 completed records replay được;8 record trạng thái không hỗ trợ/chưa kết thúc bị loại. Mỗi snapshot tiếp theo khớp duy nhất một complete move hợp lệ. Tọa độ UI chuyển sang engine x=6-row, y=9-column-row. Kiểm setup chuẩn, color/turn, capture/promotion và kết quả nếu engine terminal. Nguồn có thể kết thúc do thời gian/đầu hàng/claim trước khi engine terminal. Tài khoản đăng ký không phải chứng nhận độc lập không có trợ giúp.

Chưa có corpus puzzle solution. Chọn8 ply rõ ràng;8 ván quá ngắn bị loại,14 ván đủ dài.5 segment opening trùng split trước bị bỏ nguyên đoạn.23 segments/184 policy/value rows,144 train/16 validation/24 test; prefix đầy đủ. Validation/test chỉ có ending, không phải puzzle benchmark. Quy mô nhỏ và theo listing, không đại diện sức cờ cộng đồng.

## Test và chạy thử

10 test MiniHexchess đạt: setup/opening, promotion atomic, snapshot/illegal,100-halfmove draw, tensors/backward/permutation, source rows/grouped splits, supervised/transactional checkpoint, teacher budget, SAC/replay/full resume sau warmup và incremental FEN bằng full engine replay. Một fixture test đầu đã sửa vì dùng nước tốt sai; không đổi luật để nhận nước đó.

205 test các phần trước đạt, tổng215 test. Lõi Agent/luật Chess không đổi; Data.train thêm game selection MiniHexchess.

Đã chạy riêng: supervised2 epoch trên corpus; report end-to-end2 epoch hidden64 với1 game self-play hoàn tất278 ply,17 update SAC critic; ESP1 generation/12 game hoàn tất, validation-only, cân bằng hai bên. Lượt report chưa vượt warmup32 để cập nhật actor SAC; test riêng đi qua update33. Không tuyên bố cải thiện sức cờ do lượt RL này.

Notebook được kiểm schema, SVG XML và chạy4 code cells. Demo SAC dùng fixture counter99 công bố rõ để chạy nhanh; không gắn fixture vào corpus người. RUN_ESP mặc địnhFalse; ESP đã chạy riêng như trên. Đây là xác minh đường chạy, không phải benchmark độc lập hoặc sức cờ.

## Lưu trữ

Môi trường sẵn có AI-Work/work/xiangqi-venv, không cài package/global Java mới. Model/log: AI-Work/outputs/mini-hexchess-validation gồm supervised/, report/, population.pt, population-metrics.json, ludii.json, tests.log, regression/. Notebook demo: AI-Work/outputs/mini-hexchess-notebook. Runtime JVM home/tmp: AI-Work/work/mini-hexchess-java; test tạm: AI-Work/work/mini-hexchess-tests (lượt đầu dùng tempfile hệ thống tự xóa). IPython cache ở AI-Work/cache/ipython. Cache app quản lý không bị di chuyển.

Kiểm tra bổ sung xác nhận custom pawn cần nMoveRuleTypes=p để reset counter; cấu hình đã sửa rõ ràng, checkpoints dùng SHA INI mới. Lượt notebook self-play dài ban đầu đã dừng, thay bằng demo fixture nhanh; report từ setup chuẩn và ESP được chạy lại theo cấu hình cuối.

Đã đo điểm chậm trong pyffish: custom Betza tables khởi tạo lại mỗi call. Cache LRU giới hạn8192 mục cho kết quả trạng thái/nước đi/chuyển FEN/check bất biến; không cache Board mutable và không đổi ngữ nghĩa.10 test cuối chạy7,049 giây; report và12 ván ESP đã chạy xong với cache, gồm kiểm tra nạp lại checkpoint.
