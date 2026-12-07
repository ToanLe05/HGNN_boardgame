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
