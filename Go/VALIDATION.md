# Xác minh kỹ thuật — 09/11/2026

Môi trường macOS arm64, Python 3.12, torch 2.15.0, sgfmill 1.1.1; dùng lại môi trường trong AI-Work, không cài global.

| Bộ kiểm thử | Kết quả |
| --- | --- |
| `python -m unittest discover -s Go/tests -v` | 18 đạt |
| `python -m unittest discover -s Chess/tests -v` | 40 đạt |
| `python -m unittest discover -s Xiangqi/tests -v` | 14 đạt |
| `python -m unittest discover -s tests -v` | 4 đạt |

Tổng: **76 kiểm thử đạt**. Các adapter khác và lõi không bị sửa.

## Luật và biểu diễn

- Bàn 19×19 trống có 362 hành động gồm pass; X `[361,15]`, H `[361,361]`.
- Nhóm nối trực giao, đếm khí không trùng, bắt quân trước khi xét tự bắt; tự bắt một quân làm lặp bố trí bị PSK cấm, tự bắt nhiều quân có thể hợp lệ.
- Đối chiếu kết quả placement của mọi nước trống trên mọi bố trí 2×2 hợp lệ, cả hai màu, với thuật toán độc lập trong sgfmill; thêm 100 bước chơi có seed trên bàn 5×5.
- Ko tức thời, khác biệt quyền tái bắt với cùng bố trí nhưng khác lịch sử, khôi phục snapshot và chu kỳ dài quay lại bố trí từ 26 ply trước.
- Hai pass kết thúc, đặt quân xen giữa reset pass counter; diện tích, vùng trống trung lập, komi, hòa và không tự tháo quân chết.
- Candidate permutation, source toàn bàn, target pass -1, footprint nhóm/khí và gradient vào model dùng chung.

## Huấn luyện và persistence

- Checkpoint nạp lại đúng board size/komi/kiến trúc và từ chối metadata sai game theo cách transactional.
- Ván pass/pass hoàn tất thật: thưởng Đen/Trắng đúng dấu; không dùng ván cắt làm nhãn hòa hoặc đưa vào replay.
- Replay hai ply nối cùng người chơi, từ chối lịch sử sai; SAC critic và actor thật sự đổi trọng số, lưu/nạp đầy đủ và resume replay trống.
- Chia theo game và bỏ vị trí trùng khác split; supervised 2 epoch trên fixture, bỏ value loss khi nhãn null.
- SGF: main line/variations, pass, handicap/setup root, chuyển tọa độ; từ chối thiếu komi, sai lượt hoặc setup giữa ván. Không dùng RE của hệ luật khác làm value TT.
- ESP chạy generation nhỏ thực: 4 collaborators, 6 ván/agent, 12 ván vật lý, hai màu cân bằng và mở đầu có seed, kết thúc bằng pass/pass. Top-2/archive/resume đúng; generation có truncation không commit.
- Report pipeline giữ test đến cuối; GTP teacher kiểm tra lịch sử, pass và phản hồi không hợp lệ qua mock giao thức.

## CLI và notebook

Đã chạy CLI thật: nhập SGF → prepare 6 mẫu thành 4/1/1 train/validation/test → report 2 epoch → self-play từ actor export → resume SAC/replay. Giới hạn rollout 2 ply tạo truncation đúng giao thức; completed_training_games và sac_updates đều 0, không tạo nhãn hòa. Artifact tại `/LOCAL_HOME/Downloads/AI-Work/outputs/go-validation/`.

Tất cả code cell mặc định của `pipeline.ipynb` chạy được; SVG renderer tạo XML hợp lệ. Các cell huấn luyện và rollout tùy chọn tắt mặc định, không tự tải dependency/corpus/binary.

Chưa chạy corpus Go thật, huấn luyện dài hạn, tournament cấu hình mặc định 100 ván/agent hoặc KataGo binary/model thật. Kết quả trên xác minh kỹ thuật, không là benchmark sức mạnh chơi cờ.
