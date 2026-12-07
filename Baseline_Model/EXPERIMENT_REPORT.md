# Thí nghiệm baseline mở rộng — 18/11/2026

Đã hoàn thành 103 job: 24 train/fine-tune, 78 test và 1 job kiểm luật; 936 ván đánh giá, 0 nước sai luật, 0 ván bị cắt. Tổng thời gian bộ chạy 20.6 phút; RSS lớn nhất một tiến trình 1163 MiB. Số ván này không bao gồm self-play và arena nội bộ trainer.

## Thiết bị và hai checkpoint mới

- Model Name: MacBook Pro
- Model Identifier: MacBookPro17,1
- Chip: Apple M1
- Total Number of Cores: 8 (4 Performance and 4 Efficiency)
- Memory: 16 GB
- Đĩa trống ở lần kiểm cuối: 9.31 GiB. Memory pressure: System-wide memory free percentage: 58%.
- PGX Go 9×9: 7.309.484 byte (6,97 MiB), public go_9x9_v0, Haiku/JAX CPU.
- AlphaZero General Othello 6×6: 38.970.645 byte (37,17 MiB), public 6x100x25_best, PyTorch CPU.
- Hai weights mới tổng 44,14 MiB, không lượng tử hóa. Chọn trong các checkpoint đã xác minh phù hợp runtime có sẵn; không khẳng định nhỏ nhất tuyệt đối trong 52 descriptor, nhiều mục không có pretrained weights hoặc implementation cụ thể. Không tải TensorFlow/CUDA mới.
- Giữ 13 mục trong kế hoạch ưu tiên, 39 hoãn. Ba họ model chạy thật có bốn instance; PGX Go là instance bổ sung của PGXCheckpoint, không tăng 52 descriptor thành 53.

## Giao thức và ý nghĩa

3 seed (0,1,2); mỗi test 12 ván = 6 cặp đổi bên từ cùng opening ngẫu nhiên 2 nước. Các phase cùng game dùng cùng lịch khai cuộc. Điểm = (thắng + 0,5 hòa)/số ván; win rate chỉ đếm thắng. Mỗi dòng dưới gộp 36 ván, không gộp điểm giữa game.
KLENT train 1.024 simulator evaluations rồi fine-tune thêm cùng budget từ bản vừa train; network/loss/target gốc. AlphaZero General: native Coach 1 iteration × 4 episode, MCTS16, 2 epoch, batch64; fine-tune độc lập từ public weights. PGX native example: 1 iteration, selfplay batch2, MCTS/Gumbel4, 128 bước Hex hoặc 162 Go, train batch4; fine-tune độc lập từ public weights với Adam mới. Public checkpoints giữ nguyên.
Đây là kiểm tra pipeline và thí nghiệm compute ngắn. Pretraining budget khác nhau; không chứng minh hiệu quả học hoặc tái lập sức mạnh paper. Native PGX example không được xác nhận là recipe lịch sử của public weights.

## Kết quả đánh giá

Tên `_duel_...` là điểm PGX khi đấu KLENT; các tên còn lại ghi random/greedy. `native` là nhánh PGX vừa học bằng example gốc. `public`, `train`, `fine_tune` phân biệt checkpoint; `policy`, `mcts16` phân biệt ngân sách suy luận.

| Thí nghiệm | Game | Thắng–hòa–thua | Điểm | Sai luật / cắt | Wall (s) | RSS max (MiB) |
|---|---|---:|---:|---:|---:|---:|
| klent_train_test | Hex | 18–0–18 | 50.0% | 0 / 0 | 36.0 | 443 |
| hex_duel_train | Hex | 36–0–0 | 100.0% | 0 / 0 | 29.8 | 521 |
| klent_fine_tune_test | Hex | 18–0–18 | 50.0% | 0 / 0 | 37.2 | 448 |
| hex_duel_fine_tune | Hex | 36–0–0 | 100.0% | 0 / 0 | 27.8 | 529 |
| PGXCheckpoint_random | Hex | 36–0–0 | 100.0% | 0 / 0 | 10.6 | 286 |
| PGXGo9x9_random | Go9x9-PGX-v1 (NOT project Go Tromp-Taylor) | 36–0–0 | 100.0% | 0 / 0 | 16.9 | 349 |
| azg_public_policy_random | Othello6x6-project-v1 | 35–0–1 | 97.2% | 0 / 0 | 7.2 | 321 |
| azg_public_policy_greedy | Othello6x6-project-v1 | 30–2–4 | 86.1% | 0 / 0 | 7.5 | 320 |
| azg_public_mcts16_random | Othello6x6-project-v1 | 36–0–0 | 100.0% | 0 / 0 | 28.1 | 324 |
| azg_public_mcts16_greedy | Othello6x6-project-v1 | 35–0–1 | 97.2% | 0 / 0 | 29.3 | 326 |
| azg_train_policy_random | Othello6x6-project-v1 | 23–3–10 | 68.1% | 0 / 0 | 7.1 | 283 |
| azg_train_policy_greedy | Othello6x6-project-v1 | 5–2–29 | 16.7% | 0 / 0 | 7.8 | 286 |
| azg_train_mcts16_random | Othello6x6-project-v1 | 27–4–5 | 80.6% | 0 / 0 | 31.5 | 289 |
| azg_train_mcts16_greedy | Othello6x6-project-v1 | 21–1–14 | 59.7% | 0 / 0 | 32.9 | 289 |
| azg_fine_tune_policy_random | Othello6x6-project-v1 | 35–0–1 | 97.2% | 0 / 0 | 7.5 | 284 |
| azg_fine_tune_policy_greedy | Othello6x6-project-v1 | 30–2–4 | 86.1% | 0 / 0 | 7.2 | 284 |
| azg_fine_tune_mcts16_random | Othello6x6-project-v1 | 36–0–0 | 100.0% | 0 / 0 | 28.0 | 290 |
| azg_fine_tune_mcts16_greedy | Othello6x6-project-v1 | 36–0–0 | 100.0% | 0 / 0 | 27.9 | 288 |
| PGXCheckpoint_native_train_test | Hex | 16–0–20 | 44.4% | 0 / 0 | 20.9 | 316 |
| PGXCheckpoint_native_train_duel_train | Hex | 24–0–12 | 66.7% | 0 / 0 | 59.2 | 559 |
| PGXCheckpoint_native_train_duel_fine_tune | Hex | 19–0–17 | 52.8% | 0 / 0 | 54.9 | 561 |
| PGXCheckpoint_native_fine-tune_test | Hex | 36–0–0 | 100.0% | 0 / 0 | 15.2 | 334 |
| PGXCheckpoint_native_fine-tune_duel_train | Hex | 36–0–0 | 100.0% | 0 / 0 | 40.5 | 534 |
| PGXCheckpoint_native_fine-tune_duel_fine_tune | Hex | 36–0–0 | 100.0% | 0 / 0 | 37.8 | 564 |
| PGXGo9x9_native_train_test | Go9x9-PGX-v1 | 3–0–33 | 8.3% | 0 / 0 | 17.8 | 384 |
| PGXGo9x9_native_fine-tune_test | Go9x9-PGX-v1 | 30–0–6 | 83.3% | 0 / 0 | 18.2 | 394 |

Intervals paired bootstrap 95% (18 opening-pairs/dòng) lưu trong summary.json, có thể suy biến ở n nhỏ/toàn thắng; chỉ là mô tả có điều kiện trên số checkpoint/seed này, không là bằng chứng sức mạnh. CSV lưu score và win_rate riêng.

## Train/fine-tune và tài nguyên

| Nhánh | Số run | Wall tổng (s) | RSS max (MiB) |
|---|---:|---:|---:|
| klent_fine_tune | 3 | 106.5 | 639 |
| klent_train | 3 | 116.6 | 615 |
| azg_train | 3 | 93.4 | 771 |
| azg_fine-tune | 3 | 84.7 | 783 |
| PGXCheckpoint_native_train | 3 | 42.2 | 1112 |
| PGXCheckpoint_native_fine-tune | 3 | 39.5 | 1100 |
| PGXGo9x9_native_train | 3 | 46.8 | 1163 |
| PGXGo9x9_native_fine-tune | 3 | 46.2 | 1076 |

Native Coach selection azg_train: [[], [], ['checkpoint_1.pth.tar']]; [] nghĩa là giữ model trước đó.

Native Coach selection azg_fine-tune: [['checkpoint_1.pth.tar'], [], []]; [] nghĩa là giữ model trước đó.

Warmstart parity PGXCheckpoint_native_fine-tune: max abs differences = [0.0, 0.0, 0.0] trước update; không remap/reshape params.

Warmstart parity PGXGo9x9_native_fine-tune: max abs differences = [0.0, 0.0, 0.0] trước update; không remap/reshape params.

Wall gồm load/compile/matches, chịu ảnh hưởng các ứng dụng khác và probe có thể chạy trùng; RSS là peak từng tiến trình, không cộng tất cả thành yêu cầu RAM. Đây là chi phí hiện tại, không gồm pretraining tác giả hoặc thời gian tải/setup/viết báo cáo.

## Giới hạn tương thích và những phép không chạy

- Hex: KLENT/PGX được kiểm từng transition với luật Hex 11×11 swap của dự án.
- Go: PGX native rules khác project Tromp–Taylor (suicide, PSK, step cap). Đây là track riêng; chưa thể dùng để kết luận checkpoint chạy tốt trên project Go hoặc so với HGNN Go hiện có.
- Othello: môi trường độc lập mới trong dự án, 100 ván differential test gồm pass. Chưa nối schema HGNN/runner 16 game. Native Coach/MCTS xử hòa thành -1 cho cả hai bên; giữ nguyên source, evaluator dự án chấm hòa 0,5. Khác biệt này giới hạn khả năng đối chiếu paper.
- NumPy compatibility: tostring → tobytes chỉ ở subclass wrapper, giữ byte key. Không sửa native source, layers, loss, update hay public weights.
- KLENT giữ native seed behavior, không bảo đảm Keras init bit-for-bit. PGX example init key0 cho cả ba seed theo source; seed điều khiển selfplay/shuffle, không phải ba initialization độc lập.
- Không thử transfer giữa các game, full paper-budget run hay thực thi các descriptor chỉ có mã giả. Giữ các mục này ở trạng thái chưa làm, không tính là thất bại hay score 0.
- Lần đầu có 4 job lỗi alias NumPy và 8 job phụ thuộc bị chặn. Đã chạy lại sau cầu nối tương thích; log/previous_attempts giữ nguyên, không giấu lỗi ban đầu.

## Chạy lại và bằng chứng

- [Hướng dẫn toàn bộ và từng model](RUN_ALL_BASELINES.md)
- [Mọi điều chỉnh](MODIFICATIONS.md)
- [Suite: lệnh, trạng thái, kết quả, tài nguyên, lịch sử thử lại](resource-report/expanded/expanded_20261118/suite.json)
- [Bảng JSON và intervals](resource-report/expanded/summary.json)
- [CSV kết quả](resource-report/expanded/evaluation_summary.csv)
- [Máy, phiên bản, source và checkpoint hash](resource-report/expanded/resources_and_sources.json)
- Kiểm luật: 6 test Hex cũ và 6 test bổ sung (100 ván Othello, pass/draw/illegal, Go pass/copy và phản ví dụ suicide giữa hai luật), logs trong resource-report/expanded. Không có native tracked diff.
- Raw moves và resource report từng job ở đường dẫn output trong suite.json. Lưu chúng cùng checkpoint nếu cần kiểm toán hoặc chạy tiếp.
