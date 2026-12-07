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
