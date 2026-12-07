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
