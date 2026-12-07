# Xác minh Toono — 2026-11-12

## Luật và corpus

- Compiled Ludii1.3.14:17 vertices,28 cạnh,6 quân mỗi bên,24 nước mở đầu. Graph khoảng cách3 liên thông17 điểm. Resource portal trùng byte JAR; checksum trong topology.json/manifest/checkpoint.
- Oracle12 ván ngẫu nhiên, budget400 ply:595 vị trí được so tập endpoint moves, lượt, occupancy, capture và kết quả tự nhiên;124 captures, cả12 ván kết thúc trước budget. Không áp engine max-turn draw vào luật Python.
-6 kiểm tra tactical oracle: terminalP1/P2, quân ở trung gian không cản, nonterminal capture, quiet jump và endpoint của walk3 nhưng không shortest3 bị loại. Fixture chỉ thay setup/đặt mover, giữ nguyên play/end clauses Ludii. Topology dùng chung nguồn, không tuyên bố kiểm hình học độc lập.
-2 public trials21.539 byte:75 và68 ply, tổng143, toàn bộ12 placement actions mỗi ván và mọi capture/mover/legal-count/winner khớp. NaturalEnd, kết quảP1/P2; parser từ chối corruption ở remove effect. Đã kiểm byte URL pin commit và lưu nguyên raw/license.
-24 rows:16 train,8 validation, không test độc lập. Fallback8, giữprefix67/60, loại cả1 opening segment trùng chéo split. Value theo observed random-game outcome, không phải minimax/expert. Corpus nhỏ, không có human/puzzle corpus tìm được.

## Pipeline

15 test riêng đạt: topology/setup/connectivity, shortest3≠walk3, occupancy-independent jumps, capture/end cả hai bên, friendly landing/dedup, snapshots/invalid/action IDs, tensors/backward/permutation, source replay/corruption, splits/value perspective/history, supervised/transactional checkpoint, Data.train với test vắng, bounded teacher, SAC actor/full resume, truncation/ESP rejection, stochastic ESP balanced generation/metadata rejection/resume.

Notebook4 code cells đã chạy: public-data supervised2 epoch, self-play chuẩn32 ply kết thúc, SAC4 critic/2 actor với budget demo warmup2, save actor/SAC/replay và nạp lại. SVG kiểm XML.

Report end-to-end2 epoch, từ setup chuẩn:1 game35 ply hoàn tất,64 critic updates và32 actor updates theo budget mặc định32/32. Không tuyên bố cải thiện sức cờ từ lượt này.

ESP1 generation thực:12 trận hoàn tất,4 candidate agents, mỗi agent6 trận gồm3 P1/3 P2; temperature1,seed1729, validation-only. Có diagnostics và nạp lại archive. Đây là stochastic-policy protocol, không phải benchmark greedy. Test riêng budget1 xác nhận ván truncated khiến generation bị từ chối và không ghi archive.

Teacher smoke riêng24 rows,6 source rollout groups,3 tập, đã train1 epoch và evaluate test; không trộn vào public Data/Toono. Điểm heuristic không trở thành value target. Chưa có tập test public độc lập nên test metric trên public data lànull.

Dùng cải tiến training hiện tại: normalization/mask, SAC actor budget/telemetry và mutation diagnostics. Đăng ký Toono trong Data.train; cơ chế REQUIRED_SPLITS của Bizingo được dùng lại, không đổi mặc định các game khác. Lõi Agent không sửa.

## Lưu trữ

Không cài mới package hoặc Java global. Dùng AI-Work/work/xiangqi-venv. JVM home/tmp và fixture.lud ở AI-Work/work/toono-java; IPython cache ở AI-Work/cache/ipython; notebook model ở AI-Work/outputs/toono-notebook; report/checkpoints/logs/teacher smoke/regression ở AI-Work/outputs/toono-validation. Source/raw data nằm trong repo được người dùng chọn. Không di chuyển cache do app quản lý.

Hồi quy cuối:244 test lõi/Data/14 adapter sẵn có đạt, cộng15 test Toono =259 test đạt. Notebook/report/ESP đã chạy lại với metadata nguồn cuối và hash dataset khớp. Metric fixed-opponent cũng kiểm2 ván cắt budget1, không đếm thành hòa.
