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
