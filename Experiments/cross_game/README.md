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
$py = '.\.venv\Scripts\python.exe'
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
- `results.json` ghi đối thủ, ghế, khai cuộc và W/D/L/C của panel đường cong ở từng mốc. `final_test` ghi panel độc lập tại đúng K, hash checkpoint và giờ chấm riêng. Panel cuối dùng cùng nhóm đối thủ theo profile và hạt giống trận riêng. Hai panel có thể gặp cùng vị trí khai cuộc.
- `summary.json` ghi nAUC, kiểm duyệt phải, chênh lệch ghép cặp và CI 95% khi có từ hai seed phù hợp. Chênh lệch điểm test cuối ở `heldout_final_score`. P2 chọn biểu diễn theo nAUC trên tập phát triển.

Mỗi lệnh `run` xuất `metrics_report.md` và `metrics_report.json` trong thư mục kết quả. Có thể xuất lại từ các tệp đã lưu, kể cả khi không khởi động Java hay nạp checkpoint.

```powershell
& $py -B -m Experiments.cross_game report --run .\outputs\cross_game\p2_development
& $py -B -m Experiments.cross_game report --run .\outputs\cross_game\p2_development --output .\outputs\p2_report
```

| Metric | Cách ghi |
| --- | --- |
| Zero-shot win rate | Tỷ lệ thắng tại checkpoint 0 trước khi thu thập tương tác thích nghi. JSON ghi mẫu số và W/D/L/C. |
| Learning-curve AUC | Tích phân hình thang của score theo mốc tương tác. nAUC bằng AUC chia K. Thiếu điểm ở mốc dự kiến thì AUC và nAUC để trống. |
| Final win rate / score | Panel held-out tại K. Win rate dùng ván kết thúc theo luật. Score lấy trung bình đều theo đối thủ. `table` tính từng điểm trên các ván kết thúc theo luật. `v1` tính thêm 0,5 điểm cho ván chạm cap. |
| Interactions-to-threshold | Mốc đầu tiên quan sát thấy score đạt ngưỡng. Nếu đủ các mốc mà chưa đạt, trạng thái là `right_censored` tại K. Thiếu mốc và chưa quan sát thấy lần đạt thì ghi `incomplete`. |
| Cross-family generalization | Từng họ game, tầng, nhánh và seed. Trung bình theo họ cân bằng game sau khi lấy trung bình theo seed và chỉ tính khi đủ run có metric. `family_holdout` thuộc tập `final`. Hex mới cùng họ được ghi `same_family_final`. |
| Policy evaluations | Lượt chấm hoàn tất cộng block fitness của ứng viên EA/ESP và lượt chấm checkpoint. JSON ghi riêng block đã bắt đầu, stage quần thể, số trận, số lượt forward và số bước cập nhật. |
| Wall-clock / compute | Giây thực tế, nước thật và bước mô phỏng tìm kiếm cho nguồn, thích nghi, panel đường cong và test cuối. Nước khai cuộc của panel có bộ đếm riêng. JSON ghi thiết bị và số luồng khi có. |

`adaptation.json` và `results.json` còn ghi bộ đếm thêm, loại khỏi FIFO và lấy mẫu replay SAC/AlphaZero. AlphaZero ghi riêng các mẫu bị bỏ khi ván dừng vì hết ngân sách. Ngân sách K lấy từ bộ đếm tương tác thực tế của run.

Với run cũ chưa có panel held-out, trình xuất giữ score ở mốc K của đường cong trong JSON và để trống kết quả test cuối. Thông tin thời gian hoặc replay chưa được ghi trong run cũ cũng để trống.

Nhánh Soemers/Polygames dùng kiến trúc convolutional từ revision lưu trong kho, `LudiiGameWrapper` để sinh tensor và ánh xạ kênh, self-play AlphaZero với PUCT, và panel chung để chấm logit hợp lệ. Thiết lập ngân sách bước dùng 16 mô phỏng mỗi nước ở pilot/final và 2 ở smoke. Bộ đếm tính cả bước trong mô phỏng. Các thông số theo giờ, Ludii 1.1.6 và trình chạy C++/JNI của bài gốc nằm ở [Polygames Transfer Reproduction](../../Baseline_Model/Polygames_Transfer_Reproduction/README.md).

Phạm vi luật đã định danh gồm 11 cấu hình v1 và Qubic `standard76`. Bộ tạo nhóm truy được cạnh kề, vùng mục tiêu, đường thắng, điều kiện vòng và các ô liên quan đến quyết định theo luật Ludii của các cấu hình này. Khi thêm game, cần kiểm tra các ludeme mới, trạng thái công khai, ánh xạ nước đi và số site trước khi đưa game vào tập nghiên cứu.
