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
