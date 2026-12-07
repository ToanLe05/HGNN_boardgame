# Xác minh — 2026-11-09

## Ludii và luật

Tải game dựng sẵn `/lud/board/space/blocking/Mu Torere.lud`, chọn rõ Wheel / Adjacent Enemy to Centre. JAR1.3.14 SHA256 `248a8bde801f347bc380a4957fdb48012b4bdf234a5591c9bf7479913d73068e`.

Oracle lấy adjacency trực tiếp từ board Ludii để kiểm tra topology độc lập, rồi duyệt BFS: **1.180 trạng thái có thể tới,1.920 transitions,80 terminal states**, khớp pieces, lượt, legal moves, terminal và winner. Không quảng cáo tất cả1260 trạng thái đúng số quân đều tới được từ setup. So sánh ngẫu nhiên4 ván/166 vị trí kiểm tra bổ sung, cả4 kết thúc và khớp.

## Teacher và pipeline

Retrograde trên **1.260 trạng thái đúng số quân**:240 win,128 loss,892 game-theoretic draw theo bên đi. Bàn đầu draw dưới lối chơi tối ưu. Kiểm tra Bellman toàn bộ, nước tối ưu và remoteness thắng nhanh/thua chậm. Draw phân tích không tạo luật hòa tự động: perfect play100 lượt vẫn nonterminal, counter lặp được restore.

**11 tests MuTorere đạt**: luật vào tâm, geometry16 edges/setup, không capture, no-move loss, action/permutation/gradient, toàn tablebase, teacher/budget, supervised2 epoch, checkpoint/tag/load, Q/actor SAC thật sau warmup và resume/replay, same-player transitions, truncation, ESP/report và lỗi tải không được sinh mẫu giả. Test5 hàng từ ảnh thật giữ2 source groups, replay-legal và bảo toàn giá trị tối ưu.

**142 tests hiện có đạt**, cộng MuTorere11 = **153 tests đạt**. Lõi4, Chess40, Xiangqi14, Go18, Checker16, Agon14, Shogi17, Watermelon10, Data9. Sau bổ sung dữ liệu,11 tests MuTorere được chạy lại. Không thay luật/mạng các adapter khác; chỉ thêm MuTorere vào Data.train.

ESP test ghép4 collaborators,6 ván/cá thể →12 physical games, top2 và resume. Rollout test dùng fixture thắng1 nước để kiểm tra giao thức; không phải tournament benchmark từ bàn đầu. Generation cắt ngắn không commit.

CLI đã chạy exact teacher → prepare → report2 epoch → self_play train/resume trên6 **generated** tablebase fixtures, có provenance. Rollout bàn đầu giới hạn2 ply là truncated/result=None/0 updates/0 completed games, không ghi hòa. Complete-game SAC update được kiểm tra riêng. X[9,14], initial H[9,17], A[2,7].

## Dữ liệu thật

AiAi có9 puzzle được index nhưng tải payload không thành công do TLS/HTTP406/timeouts. Sau đó tải được2 ảnh chiến thuật Board and Pieces: **79.002 byte**, chép thủ công thành4 task/5 solver targets theo ảnh và chuỗi chỉ dẫn; không dùng sơ đồ thứ3 khác biến thể. Các phương án phòng thủ suy ra từ so sánh lựa chọn được ghi rõ và kiểm tra tablebase, không giả vờ là log trận người.

Đã chạy forward/backward, optimizer5 updates và checkpoint trên5 hàng policy-only. Chỉ2 sơ đồ gốc nên **không tạo held-out split/accuracy tổng quát**; loader phát bản unsplit, build yêu cầu thêm nguồn trước khi có3 tập. Chưa có ván người tải được. Generated tablebase/fixtures không gọi là dữ liệu tải về.

Notebook mới kiểm tra schema và thực thi các cell mặc định; preview SVG đã tạo. Notebook gốc giữ nguyên/không chạy lại. Không train dài hoặc chứng minh sức cờ.

Artifacts, log, model smoke và preview ở `/LOCAL_HOME/Downloads/AI-Work/outputs/mu-torere-validation/`; ảnh/bản chép theo yêu cầu tại Data/MuTorere. Dùng lại venv và JVM hiện có, không cài global; Java home/temp tại AI-Work/work/mu-torere-java.
