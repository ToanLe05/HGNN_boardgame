# Đối thủ cố định cho HGNN_BOARDGAME

Thư mục này lưu các bản phát hành và mã nguồn dùng để đấu thử với môi trường của dự án. [roster.json](roster.json) ghi ID, biến thể, giao thức, đường dẫn tài nguyên và ngân sách từng lượt. [RESULTS.md](RESULTS.md) ghi kết quả, tình trạng chạy và các trường hợp chưa lấp được ba đối thủ chuyên game.

## Chạy lại

Chạy từ thư mục gốc dự án trên Windows với môi trường `.venv-recovery` hiện có.

```powershell
.\.venv-recovery\Scripts\python.exe -B "Baseline_Model/FixedOpponents/arena.py" Chess --output "Baseline_Model/FixedOpponents/runs/chess-retest" --seed 1729 --opening-pairs 2
```

Mỗi seed tạo một khai cuộc dùng chung cho mọi cặp trong game. Hai đối thủ đổi bên trên cùng khai cuộc. Có thể chọn hai hoặc nhiều ID bằng `--opponents`. Dùng `--roster` để chạy một bản cấu hình riêng mà vẫn giữ được cấu hình đối chứng ban đầu. Mỗi thư mục kết quả chứa cấu hình thực tế, lịch đấu, toàn bộ nước đi, bên thắng, lý do kết thúc và thời gian chọn nước.

`completed` là ván kết thúc theo môi trường dự án. `truncated` là ván chạm giới hạn ply. `error` và `illegal_move` giữ lỗi hoặc nước engine trả về. Điểm W/D/L dùng các ván `completed`. Các lượt dùng seed cho khai cuộc. Một số engine có RNG nội bộ và giới hạn theo thời gian nên khi chạy lại, chuỗi nước có thể thay đổi.

## Mã và trọng số

Thư mục từng game chứa artifact gốc, ngoại trừ các chương trình dùng chung trong `_shared` và checkpoint AlphaZero General 6×6 đã nằm sẵn ở `../AlphaZeroGeneralCheckpoint`. `assets.json` ghi URL cố định, SHA-256 và số byte. Source tải từ GitHub được pin commit. Các adapter ở cạnh runner xử lý UCI, USI, GTP, CheckerBoard DLL, API Python hoặc API Java. Engine Ludii nhận một bản sao của context để search chạy độc lập với context dùng để dịch nước đi. Các luật và môi trường Python của dự án vẫn quyết định tính hợp lệ và kết quả.

Budget trong roster phục vụ đấu thử trên máy này. AB, MCTS, NNUE và DLL dùng đơn vị khác nhau. Số ván hiện tại đủ để kiểm tra tích hợp, còn quá ít để ước tính Elo hoặc so sánh sức mạnh ổn định. `Qubic` và `Qubic:ludii56` dùng hai tập đường thắng riêng. Lịch Go chính dùng ba file trọng số công khai khác nhau của KataGo 1.18.1 trên bàn 19×19, cùng Tromp–Taylor và komi 7,5. Log thử 9×9 và Leela Zero trong `runs/` giữ cấu hình riêng của từng lần chạy.

## Xác minh bản phát hành

[verification.json](verification.json) ghi kết quả đối chiếu hash, phiên bản runtime và hash file luật của từng game. Qubist được biên dịch từ các file `lib/*.c` gốc bằng Zig 0.14.1 với target `x86_64-windows-gnu`, `-O2`, `-fcommon` và `-shared`. ElephantEye được biên dịch từ `base/pipe.cpp` và `eleeye/*.cpp` với target `x86-windows-gnu`, `-DNDEBUG` và `-O2`. Các bản tải và mã nguồn đi kèm vẫn có trong thư mục từng engine.

## Nguồn đã đối chiếu

| Game | Nguồn chính và điều kiện sử dụng |
| --- | --- |
| Chess | [Stockfish](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19), [Berserk](https://github.com/jhonnold/berserk/releases/tag/14), [Ethereal](https://github.com/AndyGrant/Ethereal/releases/tag/v13.00). |
| Xiangqi | [Pikafish](https://github.com/official-pikafish/Pikafish/releases), [Fairy-Stockfish Xiangqi](https://github.com/fairy-stockfish/Fairy-Stockfish/releases/tag/fairy_sf_14_0_1_xq), [Fairy-Stockfish 14](https://github.com/fairy-stockfish/Fairy-Stockfish/releases/tag/fairy_sf_14), [ElephantEye](https://github.com/xqbase/eleeye). |
| Go | [KataGo](https://github.com/lightvector/KataGo/releases/tag/v1.18.1), [KataGo networks](https://katagotraining.org/networks/), [Leela Zero](https://github.com/leela-zero/leela-zero/releases/tag/v0.17), [Leela Zero networks](https://zero.sjeng.org/), [Pachi](https://github.com/pasky/pachi/releases/tag/pachi-12.90). PGX Go 9×9 trong dự án có luật superko và kết thúc khác. |
| Agon | [Ludii Agon](https://ludii.games/details.php?keyword=Agon) và [Agon Software](https://github.com/sabotrax/agon-software). Repository Agon Software tại commit đã tải chỉ có README và giấy phép. |
| Bizingo | [Ludii Bizingo](https://ludii.games/details.php?keyword=Bizingo) có engine AB và feature của game. |
| Checker | [Cake](https://www.fierz.ch/checkers.htm), [Checkers System Tal](https://github.com/Chris-Whittington-Chess/Checkers-System-Tal/releases/tag/v1.0.0), [Kingsrow English](https://edgilbert.org/EnglishCheckers/KingsRowEnglish.htm), và Ludii English Draughts. |
| GameOfY | [Ludii Y](https://ludii.games/details.php?keyword=Y) cho bàn tam giác. [Boardspace Y](https://boardspace.net/english/about_y.html) dùng bàn cong, khác topology. |
| Havannah | [Ludii Havannah](https://ludii.games/details.php?keyword=Havannah), [nghiên cứu Wanderer và Castro](https://webdocs.cs.ualberta.ca/~hayward/theses/ewalds.pdf). |
| Hex | [MoHex 2](https://github.com/linusneumann/mohex2), [Benzene](https://sourceforge.net/projects/benzene/), [Ludii Hex](https://ludii.games/details.php?keyword=Hex). PGX Hex đã có trong dự án dùng bàn 11×11. |
| MiniHexchess | [Ludii Mini Hexchess](https://ludii.games/details.php?keyword=Mini%20Hexchess), [Fairy-Stockfish variant configuration](https://github.com/fairy-stockfish/Fairy-Stockfish/wiki/Variant-configuration). Fairy-Stockfish 14 trả nước ngoài luật dự án ở vòng thử ban đầu. |
| MuTorere | [Ludii Mū Tōrere](https://ludii.games/details.php?keyword=Mu%20Torere), [phân tích Ai Ai](https://mrraow.com/uploads/AiAiReports/Mu%20Torere/Mu%20Torere.html). |
| Othello | [AlphaZero General](https://github.com/suragnair/alpha-zero-general), [Othello6x6 solver](https://github.com/yaskodama/othello6x6), [GeneralReversi](https://github.com/yasushi-iwasaki/GeneralReversi), và Ludii Reversi 6×6. AlphaZero General chạy inference gốc và lấy argmax trên các nước hợp lệ. |
| Qubic | [Qubist](https://qubic.sourceforge.net/) dành cho Qubic 76 đường thắng. [Ludii 3D Tic-Tac-Toe](https://ludii.games/details.php?keyword=3D%20Tic-Tac-Toe) là track 56 đường. |
| ScoreFour | [ScoreFourAI](https://github.com/T11retsujitu/ScoreFourAI), [score4_AI](https://github.com/mikanakim/score4_AI) và [Ludii Score Four](https://ludii.games/details.php?keyword=Score%20Four). |
| Shogi | [Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish/releases/tag/fairy_sf_14), [Sunfish4](https://github.com/sunfish-shogi/sunfish4/releases/tag/v0.1.3), [Apery](https://github.com/HiraokaTakuya/Apery/releases/tag/WCSC28), [Gikou](https://github.com/gikou-official/Gikou/releases/tag/v2.0.2). |
| Toono | [Ludii Toono](https://ludii.games/details.php?keyword=Toono) có AI metadata riêng cho game. |
| WatermelonChess | [Watermelon Chess With AI](https://github.com/wsp50317/Watermelon-Chess-With-AI) và [Ludii](https://ludii.games/download.php) chạy cấu hình luật 21 nút đã có trong dự án. |

[Hướng dẫn Ludii](https://ludii.games/downloads/LudiiUserGuide.pdf) mô tả các thuật toán. `Ludii Alpha-Beta`, `Ludii MC-GRAVE` và `Ludii Biased MCTS` là các cấu hình search từ cùng một engine. Metadata theo game khi có nằm trong JAR và trong thư mục từng game để đối chiếu.
## Giải vòng tròn chọn baseline

[Báo cáo chung của giải ngày 24/11/2026](runs/round_robin_20261124/REPORT.md) trình bày số đối thủ, W/D/L, win rate tổng và win rate trực tiếp theo game. Giải dùng cấu hình đã khóa trong `protocol.json`, cùng seed mở đầu cho mọi cặp của một game và đổi bên ở từng seed. Các ván đang chạy hoặc chạm giới hạn có trạng thái riêng.

`games.sqlite3` lưu lịch và lịch sử nước đi. `standings.json` chứa thống kê từng cặp. `selected_baselines.json` lưu cấu hình dùng để test HGNN sau khi mỗi biến thể đủ dữ liệu để chốt. Báo cáo từng biến thể nằm trong `reports/`.

Nếu tác vụ dừng, chạy lại cùng lệnh dưới đây sau khi các tiến trình của lượt cũ đã thoát. Runner giữ các ván đã ghi và đánh dấu ván bị gián đoạn. Giới hạn 100 tính cả các lượt đã bắt đầu.

```powershell
.\.venv-recovery\Scripts\python.exe -B "Baseline_Model/FixedOpponents/tournament.py" run --run "Baseline_Model/FixedOpponents/runs/round_robin_20261124" --workers 4
```

Cập nhật thủ công báo cáo từ cơ sở dữ liệu của giải.

```powershell
.\.venv-recovery\Scripts\python.exe -B "Baseline_Model/FixedOpponents/tournament_report.py" "Baseline_Model/FixedOpponents/runs/round_robin_20261124"
```
