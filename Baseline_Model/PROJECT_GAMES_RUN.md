# Chạy tất cả baseline, với hai game mới đã có trong dự án

Hai baseline bổ sung là **Sunfish NNUE cho Chess** (public net128kb8.sfnn, 7.520.548 byte) và **Fairy-Stockfish 14 HCE cho Xiangqi** (binary ARM64 927.176 byte). Chúng thuộc hai descriptor đã có trong sheet Thí nghiệm: PublicCheckpoint và Engine. Chess/Xiangqi có trong danh sách 16 game gốc ở `Experiments.config.GAMES`; không thêm hoặc thay luật game để đáp ứng yêu cầu.

```sh
cd '/LOCAL_HOME/Downloads/HGNN_boardgame'
"Baseline_Model/runtime/venv/bin/python" "Baseline_Model/run_project_games.py"
```

Lệnh chạy lại KLENT Hex, PGX Hex, PGX Go và AlphaZero General Othello với các nhánh native train/fine-tune/test sẵn có; tiếp theo chạy hai baseline mới và checkpoint HGNN Chess hiện có. PGX Go và Othello vẫn là track phụ cũ, không tính vào yêu cầu hai game mới. Những descriptor chỉ có mã giả không được tính là model đã chạy.

Mặc định 3 seed, 12 ván/test, hai bên cùng opening ngẫu nhiên hai nước. Hai engine mới chạy ở 512 và 2.048 node/nước; Sunfish còn đấu checkpoint HGNN Chess có sẵn và HGNN cũng đấu random cùng lịch opening. Giới hạn 4 giờ là timeout an toàn có thể đổi bằng `--budget-seconds`; các job chạy tuần tự. Lần đầu cần có source/binary/checkpoint như SOURCE.json, BINARY.json, CHECKPOINT.json trong folder model; bộ chạy không tải ngầm hoặc thay model khi thiếu.

Đợt đã chạy có ID `original_games_20261118`, reuse full suite ID `project_games_20261118_all`. Kết quả mới ở `Baseline_Model/resource-report/project_games/<ID>/suite.json`; phần cũ ở `Baseline_Model/resource-report/expanded/<ID-cũ>/suite.json`. Commands, nguồn checkpoint, raw moves, native search info, tài nguyên và trạng thái từng job được giữ. `--resume --run-id ID --existing-run-id ID_CU` chỉ chạy lại phần chưa hoàn thành, không ghi đè job thành công.

Chạy riêng:

```sh
"Baseline_Model/runtime/venv/bin/python" "Baseline_Model/SunfishNNUE/run.py" test --output "Baseline_Model/SunfishNNUE/runs/my_test" --games 12 --seed 2718 --nodes 512

"Baseline_Model/runtime/venv/bin/python" "Baseline_Model/FairyStockfishXiangqi/run.py" test --output "Baseline_Model/FairyStockfishXiangqi/runs/my_test" --games 12 --seed 2718 --nodes 512

"Baseline_Model/runtime/venv/bin/python" "Baseline_Model/SunfishNNUE/run.py" test --output "Baseline_Model/ProjectHGNN/runs/my_duel" --games 12 --seed 2718 --nodes 512 --project-checkpoint "Chess/report_20261106_full_20261106_204254_881385/elite_01.pt"
```

Dùng tên output mới khi chạy lại. Trong duel, điểm và W/D/L được báo từ phía **HGNN**, không phải Sunfish. HGNN checkpoint là top-1 trong một đợt native có sẵn, được chọn trước khi xem test mới, không chọn lại theo kết quả đấu. Không chuyển checkpoint Chess sang Xiangqi khác schema.

Hai baseline mới thuộc frozen track: không chỉnh source/weights. Sunfish có trainer cần corpus Lichess engine-evaluation và checkpoint float phù hợp, hiện không có trong dự án; không giả lập fine-tune từ nhãn nước đi puzzle khác objective. Fairy HCE không có neural training API. Các mode này ghi rõ trong CAPABILITIES.json, không được báo là đã train thành công. Các baseline cũ tiếp tục dùng native trainer khi đã hỗ trợ; xem RUN_ALL_BASELINES.md.

Sunfish dùng đúng net128kb8 mặc định đã được tác giả xác nhận qua thi đấu. File packed/net128.sfnn nhỏ hơn là test net, không dùng trong kết quả chính; các lượt dò ban đầu dùng nó được giữ log nhưng loại khỏi bộ đánh giá. Không tự prune/quantize/chuyển weights. Fairy dùng default handcrafted evaluation của release v14; đây là engine đối chứng, không gọi nó là mạng pretrained. Nguồn không sửa; build Mac bỏ hai flag compiler/linker không tương thích qua shim bên ngoài, chi tiết trong MODIFICATIONS.md.

Kết quả là pilot ở ngân sách ngắn, không tái lập time control giải đấu hay recipe paper. Cùng luật, khai cuộc và đổi bên giúp đánh giá triển khai; node budget của engine không tương đương chi phí một forward HGNN hay ngân sách pretraining. Truncation được giữ riêng, không đổi thành hòa và không tính thắng mặc định. Báo cáo đầy đủ ở PROJECT_GAMES_REPORT.md.
