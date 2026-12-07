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
