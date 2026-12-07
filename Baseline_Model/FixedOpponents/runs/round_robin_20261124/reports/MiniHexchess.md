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
