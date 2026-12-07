# Giải đấu chọn đối thủ cố định

Cập nhật 2026-11-24 16:56:00 (UTC+7).
Đã ghi 5400/5400 ván, gồm 4425 kết thúc theo luật, 967 chạm giới hạn và 8 lỗi hoặc gián đoạn.

Mỗi cặp có tối đa 100 ván. Các cặp trong cùng biến thể dùng cùng lịch seed và đổi bên sau mỗi khai cuộc. Mã, trọng số, ngân sách tìm kiếm và luật lấy từ roster đã khóa. Qubic 56 đường là biến thể bổ sung có bảng riêng.

Win rate = số ván thắng chia số ván kết thúc theo luật, gồm ván hòa. Ván chạm giới hạn, lỗi và gián đoạn chỉ xuất hiện ở cột tiến độ. Khi hai đối thủ cùng win rate, xét win rate đối đầu trong nhóm đồng hạng. Nếu vẫn đồng hạng, thứ tự trong roster chọn baseline vận hành. Chốt baseline sau khi lịch của biến thể đã chạy hết và có đủ dữ liệu để tính ít nhất một win rate. Cặp chưa có ván kết thúc để trống win rate trực tiếp.

| Game / biến thể | Đối thủ | Ván đã ghi / Lịch | Ván kết thúc | Baseline đã chốt | Win rate baseline |
| --- | ---: | ---: | ---: | --- | ---: |
| Chess | 3 | 300/300 | 300 | Stockfish 19 | 92.50% |
| Xiangqi | 3 | 300/300 | 298 | Pikafish 2026-09-06 | 99.49% |
| Shogi | 3 | 300/300 | 296 | Gikou 2.0.2 | 100.00% |
| Go | 3 | 300/300 | 252 | KataGo 1.18.1 g170e-b15 | 91.88% |
| Agon | 3 | 300/300 | 114 | Ludii MC-GRAVE | 55.56% |
| Bizingo | 3 | 300/300 | 11 | Ludii Alpha-Beta | 100.00% |
| Checker | 3 | 300/300 | 298 | Checkers System Tal 1.0 | 59.09% |
| GameOfY | 3 | 300/300 | 300 | Ludii MC-GRAVE | 79.00% |
| Havannah | 3 | 300/300 | 300 | Ludii Alpha-Beta | 100.00% |
| Hex | 3 | 300/300 | 300 | Ludii MC-GRAVE | 69.00% |
| MiniHexchess | 3 | 300/300 | 289 | Ludii Alpha-Beta | 99.49% |
| MuTorere | 3 | 300/300 | 55 | Ludii Alpha-Beta | 100.00% |
| Othello | 3 | 300/300 | 300 | AlphaZero General 6x6 | 69.50% |
| Qubic | 3 | 300/300 | 300 | Qubist 0.6 Intermediate | 98.50% |
| Qubic:ludii56 | 3 | 300/300 | 300 | Ludii Alpha-Beta | 80.50% |
| ScoreFour | 3 | 300/300 | 300 | ScoreFourAI | 99.50% |
| Toono | 3 | 300/300 | 282 | Ludii Alpha-Beta | 90.66% |
| WatermelonChess | 3 | 300/300 | 130 | Ludii Alpha-Beta | 100.00% |

## Chess

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 300 ván kết thúc theo luật, 0 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stockfish 19 | 200 | 185/7/8 | 92.50% | 0 | 0 |
| Berserk 14 | 200 | 100/11/89 | 50.00% | 0 | 0 |
| Ethereal 13 | 200 | 4/4/192 | 2.00% | 0 | 0 |

**Baseline để test HGNN** — Stockfish 19 (92.50%).

### Các đối thủ gặp Stockfish 19

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Berserk 14 | 8/7/85 | 8.00% |
| Ethereal 13 | 0/0/100 | 0.00% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Stockfish 19 – Berserk 14 | 100/100 | 85/7/8 | 0 | 0 |
| Stockfish 19 – Ethereal 13 | 100/100 | 100/0/0 | 0 | 0 |
| Berserk 14 – Ethereal 13 | 100/100 | 92/4/4 | 0 | 0 |


## Xiangqi

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 298 ván kết thúc theo luật, 0 ván chạm giới hạn và 2 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pikafish 2026-09-06 | 200 | 197/1/0 | 99.49% | 0 | 2 |
| Fairy-Stockfish XQ NNUE | 200 | 100/1/97 | 50.51% | 0 | 2 |
| ElephantEye | 200 | 0/0/200 | 0.00% | 0 | 0 |

**Baseline để test HGNN** — Pikafish 2026-09-06 (99.49%).

### Các đối thủ gặp Pikafish 2026-09-06

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Fairy-Stockfish XQ NNUE | 0/1/97 | 0.00% |
| ElephantEye | 0/0/100 | 0.00% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Pikafish 2026-09-06 – Fairy-Stockfish XQ NNUE | 100/100 | 97/1/0 | 0 | 2 |
| Pikafish 2026-09-06 – ElephantEye | 100/100 | 100/0/0 | 0 | 0 |
| Fairy-Stockfish XQ NNUE – ElephantEye | 100/100 | 100/0/0 | 0 | 0 |


## Shogi

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 296 ván kết thúc theo luật, 0 ván chạm giới hạn và 4 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gikou 2.0.2 | 200 | 196/0/0 | 100.00% | 0 | 4 |
| Apery WCSC28 | 200 | 99/0/97 | 50.51% | 0 | 4 |
| Fairy-Stockfish 14 Shogi | 200 | 1/0/199 | 0.50% | 0 | 0 |

**Baseline để test HGNN** — Gikou 2.0.2 (100.00%).

### Các đối thủ gặp Gikou 2.0.2

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Apery WCSC28 | 0/0/96 | 0.00% |
| Fairy-Stockfish 14 Shogi | 0/0/100 | 0.00% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Apery WCSC28 – Gikou 2.0.2 | 100/100 | 0/0/96 | 0 | 4 |
| Apery WCSC28 – Fairy-Stockfish 14 Shogi | 100/100 | 99/0/1 | 0 | 0 |
| Gikou 2.0.2 – Fairy-Stockfish 14 Shogi | 100/100 | 100/0/0 | 0 | 0 |


## Go

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 252 ván kết thúc theo luật, 48 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| KataGo 1.18.1 g170e-b15 | 200 | 147/0/13 | 91.88% | 40 | 0 |
| KataGo 1.18.1 g170e-b10 | 200 | 100/0/91 | 52.36% | 9 | 0 |
| KataGo 1.18.1 g170-b6 | 200 | 5/0/148 | 3.27% | 47 | 0 |

**Baseline để test HGNN** — KataGo 1.18.1 g170e-b15 (91.88%).

### Các đối thủ gặp KataGo 1.18.1 g170e-b15

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| KataGo 1.18.1 g170-b6 | 1/0/60 | 1.64% |
| KataGo 1.18.1 g170e-b10 | 12/0/87 | 12.12% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| KataGo 1.18.1 g170-b6 – KataGo 1.18.1 g170e-b10 | 100/100 | 4/0/88 | 8 | 0 |
| KataGo 1.18.1 g170-b6 – KataGo 1.18.1 g170e-b15 | 100/100 | 1/0/60 | 39 | 0 |
| KataGo 1.18.1 g170e-b10 – KataGo 1.18.1 g170e-b15 | 100/100 | 12/0/87 | 1 | 0 |


## Agon

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 114 ván kết thúc theo luật, 186 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ludii MC-GRAVE | 200 | 50/27/13 | 55.56% | 110 | 0 |
| Ludii Biased MCTS | 200 | 15/33/42 | 16.67% | 110 | 0 |
| Ludii Alpha-Beta | 200 | 0/38/10 | 0.00% | 152 | 0 |

**Baseline để test HGNN** — Ludii MC-GRAVE (55.56%).

### Các đối thủ gặp Ludii MC-GRAVE

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Ludii Alpha-Beta | 0/16/8 | 0.00% |
| Ludii Biased MCTS | 13/11/42 | 19.70% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta – Ludii MC-GRAVE | 100/100 | 0/16/8 | 76 | 0 |
| Ludii Alpha-Beta – Ludii Biased MCTS | 100/100 | 0/22/2 | 76 | 0 |
| Ludii MC-GRAVE – Ludii Biased MCTS | 100/100 | 42/11/13 | 34 | 0 |


## Bizingo

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 11 ván kết thúc theo luật, 289 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta | 200 | 11/0/0 | 100.00% | 189 | 0 |
| Ludii MC-GRAVE | 200 | 0/0/4 | 0.00% | 196 | 0 |
| Ludii Biased MCTS | 200 | 0/0/7 | 0.00% | 193 | 0 |

**Baseline để test HGNN** — Ludii Alpha-Beta (100.00%).
Win rate dựa trên các ván có kết quả quan sát được. Các cặp sau chưa có ván kết thúc theo luật. Ludii MC-GRAVE – Ludii Biased MCTS.

### Các đối thủ gặp Ludii Alpha-Beta

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Ludii MC-GRAVE | 0/0/4 | 0.00% |
| Ludii Biased MCTS | 0/0/7 | 0.00% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta – Ludii MC-GRAVE | 100/100 | 4/0/0 | 96 | 0 |
| Ludii Alpha-Beta – Ludii Biased MCTS | 100/100 | 7/0/0 | 93 | 0 |
| Ludii MC-GRAVE – Ludii Biased MCTS | 100/100 | 0/0/0 | 100 | 0 |


## Checker

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 298 ván kết thúc theo luật, 0 ván chạm giới hạn và 2 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Checkers System Tal 1.0 | 200 | 117/73/8 | 59.09% | 0 | 2 |
| Cake 1.89f | 200 | 108/73/17 | 54.55% | 0 | 2 |
| Ludii Alpha-Beta | 200 | 0/0/200 | 0.00% | 0 | 0 |

**Baseline để test HGNN** — Checkers System Tal 1.0 (59.09%).

### Các đối thủ gặp Checkers System Tal 1.0

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Cake 1.89f | 8/73/17 | 8.16% |
| Ludii Alpha-Beta | 0/0/100 | 0.00% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Checkers System Tal 1.0 – Cake 1.89f | 100/100 | 17/73/8 | 0 | 2 |
| Checkers System Tal 1.0 – Ludii Alpha-Beta | 100/100 | 100/0/0 | 0 | 0 |
| Cake 1.89f – Ludii Alpha-Beta | 100/100 | 100/0/0 | 0 | 0 |


## GameOfY

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 300 ván kết thúc theo luật, 0 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ludii MC-GRAVE | 200 | 158/0/42 | 79.00% | 0 | 0 |
| Ludii Biased MCTS | 200 | 129/0/71 | 64.50% | 0 | 0 |
| Ludii Alpha-Beta | 200 | 13/0/187 | 6.50% | 0 | 0 |

**Baseline để test HGNN** — Ludii MC-GRAVE (79.00%).

### Các đối thủ gặp Ludii MC-GRAVE

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Ludii Alpha-Beta | 3/0/97 | 3.00% |
| Ludii Biased MCTS | 39/0/61 | 39.00% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta – Ludii MC-GRAVE | 100/100 | 3/0/97 | 0 | 0 |
| Ludii Alpha-Beta – Ludii Biased MCTS | 100/100 | 10/0/90 | 0 | 0 |
| Ludii MC-GRAVE – Ludii Biased MCTS | 100/100 | 61/0/39 | 0 | 0 |


## Havannah

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 300 ván kết thúc theo luật, 0 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta | 200 | 200/0/0 | 100.00% | 0 | 0 |
| Ludii Biased MCTS | 200 | 95/0/105 | 47.50% | 0 | 0 |
| Ludii MC-GRAVE | 200 | 5/0/195 | 2.50% | 0 | 0 |

**Baseline để test HGNN** — Ludii Alpha-Beta (100.00%).

### Các đối thủ gặp Ludii Alpha-Beta

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Ludii MC-GRAVE | 0/0/100 | 0.00% |
| Ludii Biased MCTS | 0/0/100 | 0.00% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta – Ludii MC-GRAVE | 100/100 | 100/0/0 | 0 | 0 |
| Ludii Alpha-Beta – Ludii Biased MCTS | 100/100 | 100/0/0 | 0 | 0 |
| Ludii MC-GRAVE – Ludii Biased MCTS | 100/100 | 5/0/95 | 0 | 0 |


## Hex

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 300 ván kết thúc theo luật, 0 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ludii MC-GRAVE | 200 | 138/0/62 | 69.00% | 0 | 0 |
| Ludii Alpha-Beta | 200 | 103/0/97 | 51.50% | 0 | 0 |
| Ludii Biased MCTS | 200 | 59/0/141 | 29.50% | 0 | 0 |

**Baseline để test HGNN** — Ludii MC-GRAVE (69.00%).

### Các đối thủ gặp Ludii MC-GRAVE

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Ludii Alpha-Beta | 20/0/80 | 20.00% |
| Ludii Biased MCTS | 42/0/58 | 42.00% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta – Ludii MC-GRAVE | 100/100 | 20/0/80 | 0 | 0 |
| Ludii Alpha-Beta – Ludii Biased MCTS | 100/100 | 83/0/17 | 0 | 0 |
| Ludii MC-GRAVE – Ludii Biased MCTS | 100/100 | 58/0/42 | 0 | 0 |


## MiniHexchess

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 289 ván kết thúc theo luật, 11 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta | 200 | 197/0/1 | 99.49% | 2 | 0 |
| Ludii Biased MCTS | 200 | 24/47/118 | 12.70% | 11 | 0 |
| Ludii MC-GRAVE | 200 | 21/47/123 | 10.99% | 9 | 0 |

**Baseline để test HGNN** — Ludii Alpha-Beta (99.49%).

### Các đối thủ gặp Ludii Alpha-Beta

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Ludii MC-GRAVE | 0/0/100 | 0.00% |
| Ludii Biased MCTS | 1/0/97 | 1.02% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta – Ludii MC-GRAVE | 100/100 | 100/0/0 | 0 | 0 |
| Ludii Alpha-Beta – Ludii Biased MCTS | 100/100 | 97/0/1 | 2 | 0 |
| Ludii MC-GRAVE – Ludii Biased MCTS | 100/100 | 21/47/23 | 9 | 0 |


## MuTorere

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 55 ván kết thúc theo luật, 245 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta | 200 | 15/0/0 | 100.00% | 185 | 0 |
| Ludii Biased MCTS | 200 | 40/0/0 | 100.00% | 160 | 0 |
| Ludii MC-GRAVE | 200 | 0/0/55 | 0.00% | 145 | 0 |

**Baseline để test HGNN** — Ludii Alpha-Beta (100.00%).
Win rate dựa trên các ván có kết quả quan sát được. Các cặp sau chưa có ván kết thúc theo luật. Ludii Alpha-Beta – Ludii Biased MCTS.
Các đối thủ sau vẫn đồng hạng sau đối đầu trực tiếp. Thứ tự đã lưu trong roster quyết định baseline vận hành. Ludii Alpha-Beta, Ludii Biased MCTS.

### Các đối thủ gặp Ludii Alpha-Beta

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Ludii MC-GRAVE | 0/0/15 | 0.00% |
| Ludii Biased MCTS | 0/0/0 | — |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta – Ludii MC-GRAVE | 100/100 | 15/0/0 | 85 | 0 |
| Ludii Alpha-Beta – Ludii Biased MCTS | 100/100 | 0/0/0 | 100 | 0 |
| Ludii MC-GRAVE – Ludii Biased MCTS | 100/100 | 0/0/40 | 60 | 0 |


## Othello

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 300 ván kết thúc theo luật, 0 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| AlphaZero General 6x6 | 200 | 139/5/56 | 69.50% | 0 | 0 |
| Ludii MC-GRAVE | 200 | 98/6/96 | 49.00% | 0 | 0 |
| Ludii Alpha-Beta | 200 | 57/1/142 | 28.50% | 0 | 0 |

**Baseline để test HGNN** — AlphaZero General 6x6 (69.50%).

### Các đối thủ gặp AlphaZero General 6x6

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Ludii Alpha-Beta | 24/0/76 | 24.00% |
| Ludii MC-GRAVE | 32/5/63 | 32.00% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| AlphaZero General 6x6 – Ludii Alpha-Beta | 100/100 | 76/0/24 | 0 | 0 |
| AlphaZero General 6x6 – Ludii MC-GRAVE | 100/100 | 63/5/32 | 0 | 0 |
| Ludii Alpha-Beta – Ludii MC-GRAVE | 100/100 | 33/1/66 | 0 | 0 |


## Qubic

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 300 ván kết thúc theo luật, 0 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qubist 0.6 Intermediate | 200 | 197/0/3 | 98.50% | 0 | 0 |
| Ludii Alpha-Beta | 200 | 93/0/107 | 46.50% | 0 | 0 |
| Ludii MC-GRAVE | 200 | 10/0/190 | 5.00% | 0 | 0 |

**Baseline để test HGNN** — Qubist 0.6 Intermediate (98.50%).

### Các đối thủ gặp Qubist 0.6 Intermediate

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Ludii Alpha-Beta | 3/0/97 | 3.00% |
| Ludii MC-GRAVE | 0/0/100 | 0.00% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Qubist 0.6 Intermediate – Ludii Alpha-Beta | 100/100 | 97/0/3 | 0 | 0 |
| Qubist 0.6 Intermediate – Ludii MC-GRAVE | 100/100 | 100/0/0 | 0 | 0 |
| Ludii Alpha-Beta – Ludii MC-GRAVE | 100/100 | 90/0/10 | 0 | 0 |


## Qubic:ludii56

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 300 ván kết thúc theo luật, 0 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta | 200 | 161/0/39 | 80.50% | 0 | 0 |
| Ludii Biased MCTS | 200 | 119/0/81 | 59.50% | 0 | 0 |
| Ludii MC-GRAVE | 200 | 20/0/180 | 10.00% | 0 | 0 |

**Baseline để test HGNN** — Ludii Alpha-Beta (80.50%).

### Các đối thủ gặp Ludii Alpha-Beta

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Ludii MC-GRAVE | 10/0/90 | 10.00% |
| Ludii Biased MCTS | 29/0/71 | 29.00% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta – Ludii MC-GRAVE | 100/100 | 90/0/10 | 0 | 0 |
| Ludii Alpha-Beta – Ludii Biased MCTS | 100/100 | 71/0/29 | 0 | 0 |
| Ludii MC-GRAVE – Ludii Biased MCTS | 100/100 | 10/0/90 | 0 | 0 |


## ScoreFour

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 300 ván kết thúc theo luật, 0 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| ScoreFourAI | 200 | 199/0/1 | 99.50% | 0 | 0 |
| Ludii Alpha-Beta | 200 | 93/0/107 | 46.50% | 0 | 0 |
| Ludii MC-GRAVE | 200 | 8/0/192 | 4.00% | 0 | 0 |

**Baseline để test HGNN** — ScoreFourAI (99.50%).

### Các đối thủ gặp ScoreFourAI

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Ludii Alpha-Beta | 1/0/99 | 1.00% |
| Ludii MC-GRAVE | 0/0/100 | 0.00% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| ScoreFourAI – Ludii Alpha-Beta | 100/100 | 99/0/1 | 0 | 0 |
| ScoreFourAI – Ludii MC-GRAVE | 100/100 | 100/0/0 | 0 | 0 |
| Ludii Alpha-Beta – Ludii MC-GRAVE | 100/100 | 92/0/8 | 0 | 0 |


## Toono

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 282 ván kết thúc theo luật, 18 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta | 200 | 165/0/17 | 90.66% | 18 | 0 |
| Ludii Biased MCTS | 200 | 107/0/78 | 57.84% | 15 | 0 |
| Ludii MC-GRAVE | 200 | 10/0/187 | 5.08% | 3 | 0 |

**Baseline để test HGNN** — Ludii Alpha-Beta (90.66%).

### Các đối thủ gặp Ludii Alpha-Beta

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Ludii MC-GRAVE | 1/0/96 | 1.03% |
| Ludii Biased MCTS | 16/0/69 | 18.82% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta – Ludii MC-GRAVE | 100/100 | 96/0/1 | 3 | 0 |
| Ludii Alpha-Beta – Ludii Biased MCTS | 100/100 | 69/0/16 | 15 | 0 |
| Ludii MC-GRAVE – Ludii Biased MCTS | 100/100 | 9/0/91 | 0 | 0 |


## WatermelonChess

**3 đối thủ cố định.** 300/300 ván đã có trạng thái, 130 ván kết thúc theo luật, 170 ván chạm giới hạn và 0 lỗi hoặc gián đoạn.

Bảng xếp hạng dùng 100 ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.

| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta | 200 | 130/0/0 | 100.00% | 70 | 0 |
| Ludii MC-GRAVE | 200 | 0/0/60 | 0.00% | 140 | 0 |
| Ludii UCT | 200 | 0/0/70 | 0.00% | 130 | 0 |

**Baseline để test HGNN** — Ludii Alpha-Beta (100.00%).
Win rate dựa trên các ván có kết quả quan sát được. Các cặp sau chưa có ván kết thúc theo luật. Ludii MC-GRAVE – Ludii UCT.

### Các đối thủ gặp Ludii Alpha-Beta

| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |
| --- | ---: | ---: |
| Ludii MC-GRAVE | 0/0/60 | 0.00% |
| Ludii UCT | 0/0/70 | 0.00% |

### Kết quả từng cặp

| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |
| --- | ---: | ---: | ---: | ---: |
| Ludii Alpha-Beta – Ludii MC-GRAVE | 100/100 | 60/0/0 | 40 | 0 |
| Ludii Alpha-Beta – Ludii UCT | 100/100 | 70/0/0 | 30 | 0 |
| Ludii MC-GRAVE – Ludii UCT | 100/100 | 0/0/0 | 100 | 0 |

