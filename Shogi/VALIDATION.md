# Xác minh — 2026-11-09

Kết quả là kiểm tra kỹ thuật của pipeline; chưa đánh giá sức cờ hoặc huấn luyện trên corpus ván thực.

## Kiểm thử tự động

`python -m unittest discover -s Shogi/tests -v`: **17/17 đạt** (37,542s ở lượt xác minh cuối).

- Bàn khởi đầu 30 nước; perft depth1/2/3 = **30 / 900 / 25.470**. Kiểm tra USI↔native, bên đi SFEN, vị trí nút và copy không làm đổi cha.
- Bắt quân đã phong trở lại dạng cơ bản trong tay; tay có nhiều bản sao; typed drop source; optional/forced promotion cả hai bên; phong khi ra khỏi vùng.
- Nifu, hàng chết, tốt đã phong không cản nifu, cấm pawn-drop mate, cho phép gold-drop mate và pawn-move mate. Bộ lọc sửa khác biệt của pyffish được áp dụng ở rules và hypergraph.
- Lặp bốn lần, chiếu vĩnh viễn xử thua bên chiếu; giữ lịch sử qua snapshot/restore. SFEN đơn lẻ không giữ được lặp.
- Khai báo JSA31 thắng/24–30 trung tính ở cả hai màu, không dùng ngưỡng27/28; action toàn cục không đổi lượt vật lý vẫn có đúng dấu value/reward. 500 ply và chuỗi chiếu kéo dài qua lượt phòng thủ.
- `X[95,43]`, initial `H[95,54]`, `A[30,40]`; empty hand singleton, legal drop edges, candidate permutation, gradient tới mạng.
- Supervised chạy 2 epoch trên 6 fixture, chống rò chéo game/position, checkpoint có tag luật/game và load transactional.
- SAC cập nhật Q thật và actor thật sau warmup, lưu/khôi phục model/optimizer/RNG/replay, replay rỗng hợp lệ, same-player transitions, reward trung tính và rejection của cắt ngắn/lịch sử sai.
- ESP ghép4 cộng tác viên,6 ván/cá thể →12 physical games, top2, resume và không commit generation cắt ngắn. Để kiểm tra giao thức trong ngân sách nhỏ, tournament/report test thay rollout bằng một thế mate-in-one với nước hợp lệ được chỉ định; đây **không phải** tournament tự chơi từ opening thực.
- USI teacher kiểm tra gửi history, bỏ bound/MultiPV phụ, từ chối khai báo sai và nhận khai báo hợp lệ bằng test double. Chưa chạy với binary USI thật.

Regression các pipeline sẵn có: **106/106 đạt**: lõi4, Chess40, Xiangqi14, Go18, Agon14, Checker16. Tổng cộng **123 tests đạt**. Không sửa lõi hoặc mã các adapter đó; root README chỉ thêm link Shogi.

## Oracle độc lập

`python -m Shogi.oracle --games 8 --max-plies 150 --seed 1729`, với python-shogi1.1.1:

| Phép đo | Kết quả |
|---|---:|
| Vị trí đối chiếu legal move set/SFEN/check | 1.200 |
| Nước bắt quân | 161 |
| Nước thả quân | 135 |
| Nước phong | 44 |
| Vị trí đang chiếu | 21 |
| Sai khác | 0 |

Chạy lại sau các sửa SFEN/pawn-drop filter. Oracle xác minh chuyển trạng thái và di chuyển; không xác minh declaration/500-ply protocol. Những luật kết thúc đó được đối chiếu nguồn JSA và fixture riêng, không coi việc hai chương trình đồng ý là chứng minh toàn bộ luật.

## CLI và notebook

Đã chạy thật `records` → `engine` depth1 → `supervised --prepare` (4 train/1 validation/1 test) → `report_pipeline` 2 epoch → `self_play --train` → `self_play --resume`. Nguồn là6 ván mate-in-one synthetic có ghi provenance; không phải dữ liệu thực hay benchmark.

CLI rollout từ bàn đầu chỉ chạy2 ply để xác minh cắt ngắn: result=None, replay rỗng, SAC_updates=0, completed_training_games=0. Actor/SAC/replay vẫn lưu/khôi phục được. Việc cập nhật SAC với terminal đầy đủ được kiểm tra riêng ở unit/integration tests; không tuyên bố rollout2 ply là một ván hoàn chỉnh.

Đã thực thi cả4 code cell mặc định của notebook mới, kiểm tra schema nbformat, cú pháp toàn bộ Python và XML SVG. Board sau `7g7f,3c3d,8h2b+` có tượng trong tay và tượng đã phong trên bàn. Notebook không tự tải dữ liệu/engine hoặc huấn luyện dài. Bản notebook gốc bị cắt output vẫn giữ nguyên.

Log, dataset synthetic, model smoke, notebook đã chạy và preview SVG nằm tại `/LOCAL_HOME/Downloads/AI-Work/outputs/shogi-validation/`. Môi trường dùng lại `/LOCAL_HOME/Downloads/AI-Work/work/xiangqi-venv`; dependency tùy chọn mới: python-shogi1.1.1, IPython9.18.1 và nbformat5.11.1 cùng các dependency của chúng. Không cài global.

Giới hạn được ghi ở README: neutral episode khác một match JSA có đánh lại; không đồng hồ/thỏa thuận/trọng tài; root SFEN muộn thiếu history không khôi phục được toàn bộ trạng thái luật; chưa có corpus thực, external USI binary đã xác minh, training dài hoặc benchmark sức cờ.
