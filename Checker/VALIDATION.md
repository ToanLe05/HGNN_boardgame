# Xác minh Checker — 09/11/2026

Môi trường: macOS arm64, Python 3.12, torch 2.15.0. Optional oracle dùng JPype1 1.7.1, Java 25.0.2 từ jdk4py 25.0.2.1 và Ludii JAR đã có. Không cài thêm dependency hoặc Java toàn hệ thống cho task này.

| Bộ kiểm thử | Kết quả |
| --- | --- |
| `python -m unittest discover -s Checker/tests -v` | 16 đạt |
| `python -m unittest discover -s Agon/tests -v` | 14 đạt |
| `python -m unittest discover -s Go/tests -v` | 18 đạt |
| `python -m unittest discover -s Xiangqi/tests -v` | 14 đạt |
| `python -m unittest discover -s Chess/tests -v` | 40 đạt |
| `python -m unittest discover -s tests -v` | 4 đạt |

Tổng **106 kiểm thử đạt**. Không sửa các adapter khác hoặc lõi dùng chung.

## Luật và biểu diễn

- Thế đầu 12+12 quân, 7 nước hợp lệ; perft full-turn depth 1..4 = 7 / 49 / 302 / 1.469.
- Quân thường chỉ đi/bắt tiến, vua đi/bắt một bước theo hai chiều; bắt bắt buộc nhưng không bắt tối đa; từ chối chuỗi bắt chưa hoàn tất.
- Phong vua kết thúc lượt cả hai bên; không tiếp tục nhảy ngược bằng vua vừa phong. Man được bắt king.
- Quân bị bắt được xử lý đúng khi sinh chuỗi; không nhảy cùng quân hai lần. Vua có thể quay về source.
- Fixture hai đường `c3:e1:g3:e5:c3` và `c3:e5:g3:e1:c3` có source/target/footprint giống nhau nhưng action identity và ordered path features khác nhau.
- No-move là thua; không tự hòa do ít material. Repetition restore đúng; lần thứ ba thực tế mới hòa. Clock 80 reset khi bất kỳ man di chuyển hoặc có capture.
- X `[64,16]`, H `[64,24]` ở thế đầu; action features 36; permutation, footprint đầy đủ, terminal observation rỗng và gradient vào model dùng chung.

## Đối chiếu Ludii

Chạy 8 ván seed 1729, tối đa 300 full turns/ván:

- 495 trạng thái được so sánh; ghép các hop cùng lượt Ludii thành full paths trước khi kiểm tra.
- Tập full paths, placement, mover khi đang chơi, phong vua và kết quả thắng khớp.
- 149 quân bị bắt, 22 lượt multi-jump, 20 lần phong vua, 7 kết quả thắng.
- Một ván kết thúc bằng hòa tự động của pipeline. Resource Ludii không chứa protocol hòa 3/80; oracle kiểm tra raw movement tại ranh giới này nhưng không coi Ludii là bằng chứng cho phân xử hòa.

JAR SHA-256: `248a8bde801f347bc380a4957fdb48012b4bdf234a5591c9bf7479913d73068e`. Báo cáo: `/LOCAL_HOME/Downloads/AI-Work/outputs/checker-validation/ludii_comparison.json`. Đối chiếu trên các quỹ đạo kiểm tra không là chứng minh tương đương mọi trạng thái.

## Học, dữ liệu và persistence

- Search teacher chứng minh win-in-one, để null khi chỉ có heuristic và từ chối xuất nhãn khi budget hết.
- Prepare/split/source hash, chặn vị trí trùng khác split, supervised 2 epoch trên fixture.
- PDN numeric GameType 21: comments, main line/variations, ghi full capture route và từ chối endpoint shorthand mơ hồ, sai variant, FEN/setup hoặc malformed input.
- Self-play hoàn tất thật trên các thế forced-capture, không mock policy: thưởng đúng dấu, critic và actor SAC thực sự đổi trọng số, checkpoint/SAC/replay roundtrip, kể cả replay trống.
- Transition cùng bên qua hai full turns, draw reward 0 cho hai bên, từ chối history sai và ván truncated. Snapshot giữ full paths, không chỉ endpoints.
- ESP generation nhỏ: 4 collaborators, 6 ván/agent, 12 ván vật lý, top-2/resume và rollback khi có ván cắt. Kiểm thử adapter dùng các ván forced-capture một lượt trên fixture thay opening thường, không là benchmark từ thế đầu.
- Report giữ test tới cuối RL; không dùng test để chọn epoch/fitness.

## CLI, notebook và giới hạn

Đã chạy CLI thật: nhập PDN mẫu 6 positions → search teacher depth 1 trên 6 thế thắng → prepare 4/1/1 train/validation/test → report 2 epoch → self-play từ actor export → resume SAC/replay. Rollout giới hạn 2 full turns từ thế đầu ghi truncated, không gán hòa hoặc tạo RL terminal giả; completed_training_games và sac_updates đều 0 trong lượt CLI smoke này.

Tất cả cell mặc định của `pipeline.ipynb` chạy được, gồm hai full routes trùng endpoints; SVG XML hợp lệ. Các cell train/rollout dài hạn tắt mặc định. `../Checker.ipynb` giữ nguyên.

Artifact ở `AI-Work/outputs/checker-validation`; dùng lại venv/cache/portable Java hiện có. Java scratch ở `AI-Work/work/checker-java`; vị trí đã ghi trong `AI-Work/LOCATIONS.md`. App-managed data/cache chưa được di chuyển.

Chưa huấn luyện corpus thật, đo sức mạnh với engine mạnh/tablebase hoặc chạy tournament mặc định 100 ván/agent. Các mẫu nhân tạo và kết quả trên dùng xác minh kỹ thuật.
