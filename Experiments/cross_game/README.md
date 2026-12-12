# Chuyển giao tác nhân giữa các trò chơi bàn cờ

Pipeline dùng cùng máy luật Ludii 1.3.14 và cùng hợp đồng tensor cho mọi tác nhân GNN/HGNN. Trọng số của actor độc lập với số đỉnh, số nhóm quan hệ và số nước hợp lệ. Mỗi lần thích nghi SAC tạo critic, optimizer và replay mới.

## Cấu hình thí nghiệm

| Lệnh | Phép so sánh |
| --- | --- |
| `--profile v1 --phase p1` | GNN + SAC, học trước từ ba game nguồn và học từ đầu. |
| `--profile v1 --phase p2` | GNN/HGNN × học trước/học từ đầu, dùng SAC. |
| `--profile v1 --phase p3` | SAC, tiến hóa toàn mạng và ESP khởi tạo từ cùng actor nguồn của biểu diễn được chọn ở P2. |
| `--profile v1 --phase factorial` | Hai biểu diễn × ba cách thích nghi từ học trước. |
| `--profile table --phase p1` | HGNN + SAC + ESP với transfer/scratch. Cặp Hex bổ sung hai nhánh Soemers/Polygames. |
| `--profile table --phase p2` | GNN/HGNN × transfer/scratch, dùng SAC + ESP. |
| `--profile table --phase p3` | Ba cách thích nghi × transfer/scratch trên HGNN. Hai phương pháp tiến hóa có cùng lịch fitness, top-k và RL. |
| `--profile table --phase factorial` | Hai biểu diễn × ba cách thích nghi × transfer/scratch. |

`--phase all` tái sử dụng cùng run khi kiến trúc, phương pháp, khởi tạo, ngân sách, game và seed trùng nhau. `--profile table` huấn luyện mỗi actor nguồn trên game A của cặp. Cặp pilot là Score Four → Qubic `standard76` và Hex 7×7 → Hex 9×9. `--profile v1` tiếp tục dùng cấu hình Qubic `ludii56` và phép chia trong giao thức. Có thể xem các game, ngân sách, siêu tham số và nhánh đã bung bằng lệnh `plan`.

## Chạy kiểm tra

Chạy từ gốc dự án bằng môi trường có PyTorch và JPype. Bộ nạp ưu tiên Java 21 trong `tools/java`. Có thể chỉ định thư viện JVM bằng `--jvm` trước tên lệnh.

```powershell
$py = '.\.venv-esp\Scripts\python.exe'
& $py -B -m Experiments.cross_game verify
& $py -B -m Experiments.cross_game hex-transfer --steps 128
& $py -B -m Experiments.cross_game run --profile v1 --size smoke --phase all
& $py -B -m Experiments.cross_game run --profile table --size smoke --phase all --target qubic_standard76 --width 16 --source-steps 2304 --target-steps 2304
& $py -B -m Experiments.cross_game run --profile table --size smoke --phase p1 --target hex9 --width 16
```

`verify` kiểm tra luật và số vị trí, khả năng chấm danh sách nước hợp lệ, tính bất biến khi đổi thứ tự và ánh xạ kênh Hex của Polygames. `hex-transfer` huấn luyện ngắn hai actor trên Hex 7×7, lưu checkpoint và kiểm tra trên Hex 9×9 với dung sai tuyệt đối `1e-5`. Báo cáo ghi hash tham số, logit sai lệch lớn nhất, số nước được chấm và các trạng thái có swap. `smoke` dùng seed kỹ thuật và cỡ tính toán nhỏ. Một nhánh tiến hóa chỉ thay actor được báo cáo sau khi hoàn thành cả thế hệ. Có thể tăng `--source-steps` và `--target-steps` của smoke để kiểm tra thêm thế hệ.

## Lập kế hoạch và chạy ngân sách nghiên cứu

```powershell
& $py -B -m Experiments.cross_game plan --profile table --size pilot --phase all
& $py -B -m Experiments.cross_game run --profile v1 --size pilot --phase p2 --output .\outputs\cross_game\p2_development
& $py -B -m Experiments.cross_game plan --profile v1 --size final --phase all
& $py -B -m Experiments.cross_game run --profile v1 --size final --phase all --validation .\outputs\cross_game\p2_development\summary.json
```

Thêm `--target` hoặc `--seed` nhiều lần để chạy một phần lưới. Việc chọn biểu diễn cho P3 cuối dùng kết quả P2 có đủ tập phát triển và seed theo v1. Thư mục của một lượt `run` là đường dẫn mới. `--output` cho phép đặt thư mục riêng cho từng lượt. Với `final`, pipeline lưu thông tin checkpoint nguồn và đối thủ lưu trữ trước khi thích nghi, sau đó tạo toàn bộ checkpoint đích trước khi mở bảng điểm.

## Báo cáo

- `plan.json` lưu cấu hình, hash của giao thức, mã triển khai và biến thể luật. `sources.json` ghi checkpoint, hash trọng số, thống kê tính toán và ngân sách trên từng game nguồn.
- `adaptation.json` ghi số nước thật, số bước mô phỏng tìm kiếm, số lần cập nhật, số ván dừng do hết ngân sách và checkpoint ở 0%, 10%, 25%, 50%, 100%. Ván fitness dùng ngân sách thích nghi. Ván chấm checkpoint có bộ đếm riêng.
- `evolution.json` lưu tổ hợp đội, điểm fitness, cá thể được chọn SAC, điểm trước RL, sau RL, sau gộp, credit và thế hệ hoàn tất. RL tự đấu dùng 256 bước cho mỗi cá thể được chọn ở lịch pilot/final. Các lịch smoke dùng 20 bước. Khi hết K giữa thế hệ, checkpoint là actor của thế hệ hoàn tất gần nhất.
- `results.json` ghi đối thủ, ghế, khai cuộc và W/D/L/C. `summary.json` ghi điểm tại 0, điểm tại K, nAUC, mốc đạt 0,55, lượt kiểm duyệt phải, chênh lệch ghép cặp và CI 95% khi có từ hai seed phù hợp. `table` tính S trên các ván hoàn tất theo luật. `v1` tính 0,5 điểm cho ván cap. Cả hai ghi riêng tỷ lệ cap.

Nhánh Soemers/Polygames dùng kiến trúc convolutional từ revision lưu trong kho, `LudiiGameWrapper` để sinh tensor và ánh xạ kênh, self-play AlphaZero với PUCT, và panel chung để chấm logit hợp lệ. Thiết lập ngân sách bước dùng 16 mô phỏng mỗi nước ở pilot/final và 2 ở smoke. Bộ đếm tính cả bước trong mô phỏng. Các thông số theo giờ, Ludii 1.1.6 và trình chạy C++/JNI của bài gốc nằm ở [Polygames Transfer Reproduction](../../Baseline_Model/Polygames_Transfer_Reproduction/README.md).

Phạm vi luật đã định danh gồm 11 cấu hình v1 và Qubic `standard76`. Bộ tạo nhóm truy được cạnh kề, vùng mục tiêu, đường thắng, điều kiện vòng và các ô liên quan đến quyết định theo luật Ludii của các cấu hình này. Khi thêm game, cần kiểm tra các ludeme mới, trạng thái công khai, ánh xạ nước đi và số site trước khi đưa game vào tập nghiên cứu.
