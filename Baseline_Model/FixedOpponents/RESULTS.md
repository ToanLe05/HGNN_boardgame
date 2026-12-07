# Kết quả đấu thử

Các lịch đấu chính ghi 102 ván trên 17 game. Replay xác nhận 12,818 nước, 84 ván kết thúc theo luật, 18 ván chạm giới hạn và 0 ván dừng vì lỗi hoặc nước không hợp lệ.

Mỗi cặp có hai lượt đổi bên theo cùng khai cuộc. Tỉ số W/D/L chỉ dùng ván đã kết thúc.

| Game | Đối thủ | Kết thúc | Chạm giới hạn | Lỗi | Replay |
| --- | --- | ---: | ---: | ---: | --- |
| Agon | Ludii Alpha-Beta · Ludii MC-GRAVE · Ludii Biased MCTS | 2 | 4 | 0 | [Log](runs/verification1/Agon/games.jsonl) |
| Bizingo | Ludii Alpha-Beta · Ludii MC-GRAVE · Ludii Biased MCTS | 0 | 6 | 0 | [Log](runs/verification1/Bizingo/games.jsonl) |
| Checker | Checkers System Tal 1.0 · Cake 1.89f · Ludii Alpha-Beta | 6 | 0 | 0 | [Log](runs/specialized/Checker/games.jsonl) |
| Chess | Stockfish 19 · Berserk 14 · Ethereal 13 | 6 | 0 | 0 | [Log](runs/pilot/Chess/games.jsonl) |
| GameOfY | Ludii Alpha-Beta · Ludii MC-GRAVE · Ludii Biased MCTS | 6 | 0 | 0 | [Log](runs/verification1/GameOfY/games.jsonl) |
| Go 19×19 | KataGo 1.18.1 g170-b6 · KataGo 1.18.1 g170e-b10 · KataGo 1.18.1 g170e-b15 | 5 | 1 | 0 | [Log](runs/exact_public/Go/games.jsonl) |
| Havannah 8 | Ludii Alpha-Beta · Ludii MC-GRAVE · Ludii Biased MCTS | 6 | 0 | 0 | [Log](runs/verification1/Havannah/games.jsonl) |
| Hex 13×13 | Ludii Alpha-Beta · Ludii MC-GRAVE · Ludii Biased MCTS | 6 | 0 | 0 | [Log](runs/verification1/Hex/games.jsonl) |
| MiniHexchess | Ludii Alpha-Beta · Ludii MC-GRAVE · Ludii Biased MCTS | 6 | 0 | 0 | [Log](runs/compatible/MiniHexchess/games.jsonl) |
| MuTorere | Ludii Alpha-Beta · Ludii MC-GRAVE · Ludii Biased MCTS | 2 | 4 | 0 | [Log](runs/verification1/MuTorere/games.jsonl) |
| Othello 6×6 | AlphaZero General 6x6 · Ludii Alpha-Beta · Ludii MC-GRAVE | 6 | 0 | 0 | [Log](runs/verification1/Othello/games.jsonl) |
| Qubic standard76 | Qubist 0.6 Intermediate · Ludii Alpha-Beta · Ludii MC-GRAVE | 6 | 0 | 0 | [Log](runs/qubist/Qubic/games.jsonl) |
| ScoreFour | ScoreFourAI · Ludii Alpha-Beta · Ludii MC-GRAVE | 6 | 0 | 0 | [Log](runs/verification1/ScoreFour/games.jsonl) |
| Shogi | Apery WCSC28 · Gikou 2.0.2 · Fairy-Stockfish 14 Shogi | 6 | 0 | 0 | [Log](runs/exact_public/Shogi/games.jsonl) |
| Toono | Ludii Alpha-Beta · Ludii MC-GRAVE · Ludii Biased MCTS | 6 | 0 | 0 | [Log](runs/verification1/Toono/games.jsonl) |
| WatermelonChess | Ludii Alpha-Beta · Ludii MC-GRAVE · Ludii UCT | 3 | 3 | 0 | [Log](runs/verification1/WatermelonChess/games.jsonl) |
| Xiangqi | Pikafish 2026-09-06 · Fairy-Stockfish XQ NNUE · ElephantEye | 6 | 0 | 0 | [Log](runs/xiangqi_verified/Xiangqi/games.jsonl) |
| Qubic Ludii 56 (bổ sung) | Ludii Alpha-Beta · Ludii MC-GRAVE · Ludii Biased MCTS | 6 | 0 | 0 | [Log](runs/verification1/Qubic_ludii56/games.jsonl) |

## Sức mạnh và khả năng tương thích

- Các mục Ludii dùng engine chung với các thuật toán search khác nhau. Metadata riêng của game có mặt ở các game được Ludii hỗ trợ. Ba cấu hình Ludii không tương đương ba checkpoint huấn luyện độc lập.
- Checker có hai engine chuyên game đã chạy là Cake và Checkers System Tal. Vị trí thứ ba là Alpha-Beta của Ludii. Xem danh sách Xiangqi trong bảng để biết cấu hình được xác nhận, cùng log UCCI của ElephantEye.
- Othello có checkpoint AlphaZero General 6×6. ScoreFourAI thực thi search Python gốc với depth cố định. Các nguồn bổ sung chỉ có source hoặc chưa được tích hợp nằm trong thư mục game.
- Qubic standard76 chạy Qubist 0.6 ở cấu hình Intermediate. Thư viện Qubist được build từ mã C nguyên trạng và đối chiếu cả 76 đường thắng trước khi chơi. Adapter Ludii dùng danh sách 76 đường từ môi trường dự án. Qubic 56 đường của Ludii có lịch đấu riêng. MuTorere, Toono, Bizingo, Agon, Havannah, Hex, GameOfY và WatermelonChess vẫn thiếu ba engine độc lập tương thích.
- Lịch Go chính dùng ba checkpoint KataGo công khai và Tromp–Taylor. Các lượt chạy Go 9×9 với Pachi và KataGo 10 block là kiểm tra riêng. Lượt thử Leela Zero 19×19 gặp timeout trên Windows.
- MiniHexchess dùng Ludii sau khi bản Fairy-Stockfish 14 trả nước không hợp lệ ở lượt ban đầu. Shogi chuyển ba engine sang USI depth 4 sau khi cấu hình thời gian rất ngắn khiến Gikou trả resign.
- Các lịch chạy ban đầu có thể chứa lỗi do khác biến thể hoặc lỗi cầu nối. Bảng trên trỏ đến lượt dùng để đánh giá tích hợp. Xem [kết quả có cấu hình và W/D/L](results.json) và [nguồn và SHA-256](assets.json).
