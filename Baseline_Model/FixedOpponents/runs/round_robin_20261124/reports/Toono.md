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
