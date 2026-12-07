# Điều phối thí nghiệm nhiều trò chơi

Chạy từ `D:\HGNN_boardgame` bằng `.venv-recovery\Scripts\python.exe`.
`Experiments.config.GAMES` đăng ký 16 trò chơi; mỗi adapter giữ luật riêng.
Mạng dùng chung nhận đặc trưng qua ánh xạ có phiên bản, không tự suy ra luật
hay coi checkpoint native của các game khác nhau là tương thích.

## Kiểm tra cấu hình

```powershell
& '.\.venv-recovery\Scripts\python.exe' -B -m Toono.run_pipeline --dry-run
& '.\.venv-recovery\Scripts\python.exe' -B -m Toono.run_pipeline --dry-run --set supervised.max_epochs=1
```

`--config` đọc JSON cấu hình, `--set section.key=JSON` ghi đè từng giá trị,
`--output` chọn đích lưu. `--dry-run` chỉ in cấu hình đã kiểm tra, không train.
Khi bỏ `--output`, runner từng game lưu dưới `outputs/boardgame-experiments/`.

## Các mô-đun

| Tệp | Vai trò |
| --- | --- |
| `config.py`, `cli.py` | Giá trị mặc định, kiểm tra và hợp nhất cấu hình |
| `adapters.py` | Giao diện board, observation, action, tensor và nạp dữ liệu |
| `universal.py` | Ánh xạ đặc trưng, network chung và checkpoint có fingerprint |
| `learning.py` | Supervised, rollout, SAC và trạng thái learner |
| `evolution.py` | Chọn cha, lai ghép, đột biến và bảo vệ elite |
| `runner.py` | Điều phối một game, chọn theo validation, rồi đo test |
| `suite.py` | Các lượt same-game, zero-shot, fine-tune và scratch |
| `reporting.py` | JSON, hình và báo cáo |

## Chạy một game hoặc một suite

Bỏ `--dry-run` sẽ thực hiện huấn luyện theo ngân sách đã cấu hình. Chọn thư mục
output mới cho mỗi thí nghiệm. Cấu hình game nằm trong `<Game>/pipeline_config.json`;
cấu hình nhiều game nằm trong `Experiments/suite_config.json`.

```powershell
& '.\.venv-recovery\Scripts\python.exe' -B -m Experiments.suite --config Experiments/suite_config.json
```

`train_games` chọn game nguồn, `test_games` chọn game đích, `modes` chọn các nhánh.
`game_overrides` cấu hình theo game; `fine_tune_overrides` và `scratch_overrides`
điều chỉnh ngân sách các nhánh tương ứng. Khi `output` là `null` hoặc bị bỏ qua,
suite tạo thư mục mới `outputs/boardgame-experiments/suite_<timestamp>/` và ghi
đường dẫn đã dùng vào `suite_protocol.json`. Một đích đã có protocol được bảo vệ
khỏi ghi đè. Xem mã hiện tại trước khi dùng các khóa lịch sử ngoài giao diện này.

Zero-shot giữ nguyên trọng số nguồn. Fine-tune có cập nhật trên game đích;
scratch khởi tạo mạng mới. Các nhánh dùng dữ liệu đích và đối thủ target-initial
cố định. Chúng là các phép thử kỹ thuật; cần nhiều seed và ngân sách phù hợp
trước khi suy luận về chất lượng chuyển giao.

Dữ liệu không có được ghi là unavailable. Chỉ khi cấu hình yêu cầu
`data.missing_policy="generate_teacher"`, runner mới tạo dữ liệu teacher và ghi
nguồn riêng; dữ liệu đó không được gọi là ván người hoặc puzzle tải được.
Ván bị cắt không được đổi thành hòa hoặc đưa vào replay như ván hoàn tất.

## Kiểm thử

```powershell
& '.\.venv-recovery\Scripts\python.exe' -B -m unittest discover -s Experiments/tests -v
```

Kiểm thử bao gồm forward của 16 adapter, schema checkpoint, chuyển đổi native,
SAC, lai/đột biến, khóa test, truncation và các nhánh chuyển giao trên ngân sách
nhỏ. Dependency JAX/PGX/KLENT thuộc các baseline tùy chọn, không cần để chạy lõi HGNN.
