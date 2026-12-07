# Xác minh Score Four — 2026-11-09

## Luật độc lập

Dùng Score Four chính thức trong Ludii1.3.14, không dùng bản luật do dự án tự viết làm oracle. So sánh từng column/level/ownership, mover, tập cột hợp lệ, terminal và người thắng.

- 100 ván random với seed1729,2.951 vị trí kiểm,100 ván kết thúc thắng, không có sai khác.
- Một fixture hòa được tạo riêng, có witness hợp lệ64 ply. Python không tìm thấy đường thắng; Ludii kết thúc với ranking1.5/1.5 sau hai forced pass. Adapter chỉ gộp hai lượt không có lựa chọn này khi **bàn thực sự đầy và không có đường thắng**; không cho pass trong tập action. Fixture không phải dữ liệu tải từ Internet.
- Test riêng xác nhận76 đường duy nhất:48 theo trục,24 chéo mặt phẳng,4 chéo không gian; thắng dọc cột/chéo không gian, gravity, cột đầy và cấm đi tiếp sau terminal. Oracle random không phải chứng minh vét cạn mọi thế4×4×4.

`Score Four.lud` giữ nguyên resource của JAR, checksum JAR nằm trong báo cáo oracle. Bàn đầy được xử lý hòa thật; `max_plies` chỉ là cắt vận hành và không phát nhãn hòa/replay.

## Dữ liệu đã tải

Opening book nguồn có1.221 canonical positions. Đã giải mã và kiểm toàn bộ: occupancy không chồng, gravity, count/parity/ply, nonterminal, target và canonical D4. Đúng876 mục có depth10/14/16;345 mục depth=0 bị loại. Không thực thi Python tải xuống; nguồn có49.567 byte corpus và99.534 byte gồm mã/tài liệu tham chiếu.

876 rows policy-only:613 train,131 validation,132 test. Loader và supervised trainer kiểm canonical D4 chéo split, kể cả ảnh xoay/phản chiếu. Đây là chia **thế trong một book**, không có các ván/book độc lập. Các thế đều khai cuộc ply0..9 và có thể là tổ tiên/hậu duệ trong cây mở đầu. Điểm engine không phải xác suất thắng hoặc giá trị minimax; mọi value nguồn=`None`, metrics value_mse=`null`, value_labels=0. Không cắt cửa sổ ván người hoặc tạo prefix giả từ static bitboards.

Chưa tải được corpus human-vs-human hoặc puzzle kèm lời giải phù hợp. Dữ liệu dùng train là published engine analysis; không gắn nhãn puzzle/record người cho876 mẫu này.

## Pipeline và hồi quy

**14 test ScoreFour đạt**: hình học76 đường, gravity/cột đầy/tọa độ, terminal/snapshot, hòa có witness64 ply, thắng chéo không gian, tensors/candidate permutation/backward, decoder toàn book, D4 split/policy-only, hash lock, teacher/budget, same-player replay gồm hòa, supervised/checkpoint transactional, SAC actor sau warmup/resume và ESP/report.

**182 test hồi quy đạt**: lõi4, Chess40, Xiangqi14, Go18, Checker16, Agon14, Shogi17, WatermelonChess10, MuTorere11, Hex14, GameOfY15, Data9. Tổng **196 test đạt**. Data.train thêm lựa chọn ScoreFour và báo counts cho kind thực có trong dữ liệu, gồm `analysis`; luật Chess/lõi Agent không đổi.

Các lượt chạy riêng ngoài unit test:

1. `Data.train`:2 epoch hidden16 trên toàn876 hàng, có backward, chọn/load checkpoint theo validation, đánh giá test cuối. Value không biết giữ policy-only.
2. Report end-to-end:2 epoch hidden64 trên876 hàng,3 ván self-play thật dài35/15/31 ply,4 update SAC critic; lưu actor/learner/replay/report. Lượt ngắn chưa qua warmup32 để cập nhật actor bằng SAC; test riêng đã xác minh actor sau warmup, không tuyên bố lượt này chứng minh cải thiện RL.
3. ESP thật:4 cộng tác viên,1 thế hệ với12 ván hoàn tất. Mỗi cộng tác viên3 ván P1 và3 ván P2; fitness chỉ dùng validation. Lưu checkpoint và metrics.
4. Notebook kiểm schema và chạy đủ5 cell code, gồm data, SVG4 layers, supervised, self-play/SAC và cả nhánh ESP tùy chọn. Source để `RUN_ESP=False` cho chạy nhanh; bản xác minh bật True. SVG được kiểm XML.

Đây là kiểm tính đúng/đường chạy, không phải benchmark sức cờ, khả năng giải puzzle hoặc so với người. Corpus nhỏ, hữu hạn, có quan hệ khai cuộc; cần nguồn độc lập trước khi đánh giá các mục tiêu đó.

## Artifact và môi trường

Tái sử dụng `AI-Work/work/xiangqi-venv` với torch/numpy/IPython/nbformat/JPype1/jdk4py đã có; không cài dependency/global Java mới.

Model/log: `/LOCAL_HOME/Downloads/AI-Work/outputs/score-four-validation/`, gồm `supervised/`, `report/`, `population.pt`, `population-metrics.json`, `ludii.json`, `score-four-tests.log`, `regression/`, `pipeline.executed.ipynb`. Notebook demo: `AI-Work/outputs/score-four-notebook/`. CLI mặc định: `AI-Work/outputs/score-four/`.

JVM tmp/home: `AI-Work/work/score-four-java/`; test tạm: `AI-Work/work/score-four-tests/`; IPython cache: `AI-Work/cache/ipython`, history trong bộ nhớ. Các test Chess cũ tiếp tục tự tạo/xóa file tạm nội bộ như trước.
