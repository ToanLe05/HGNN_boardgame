# Đánh giá tài nguyên và kế hoạch rút gọn

Giới hạn người dùng: **tối đa 2 giờ, chỉ kiểm tra pipeline**. Máy Apple M1 8 core, RAM 16 GiB, CPU được dùng cho JAX. Đĩa trống đầu đợt khoảng 10 GiB. Chỉ hai baseline được chạy; những số ở phần kịch bản toàn bộ không phải kết quả đo của 52 mô hình.

## Phép đo thật trong đợt này

| Công việc | Wall time (giây) | RAM RSS đỉnh (MiB) | Kết quả |
|---|---:|---:|---|
| KLENT train 256 bước | 25.56 | 572.0 | Lưu checkpoint, original network 1.842.224 tham số |
| KLENT vs random 6 ván | 7.95 | 437.5 | 4 thắng / 0 hòa / 2 thua, 6/6 hoàn tất, 0 nước sai |
| PGX vs random 6 ván | 3.24 | 282.5 | 6 thắng / 0 hòa / 0 thua, 6/6 hoàn tất, 0 nước sai |
| PGX vs KLENT 4 ván | 5.70 | 517.7 | 4 thắng / 0 hòa / 0 thua, 4/4 hoàn tất, 0 nước sai |

Tổng bốn tiến trình đo: **42.45 giây**, gồm load/warm-up của từng tiến trình, không gồm download/cài dependency/kiểm thử/sửa báo cáo. CPU user+system có thể cao hơn wall time do nhiều thread. Không suy thời gian train đầy đủ bằng cách nhân tuyến tính pilot 256 bước: batch/JIT/throughput của cấu hình gốc khác.

Đã kiểm tra thêm lệnh điều phối chạy nối tiếp từ đầu: hoàn tất trong **28,24 giây**, KLENT vs random **6/6**, PGX vs random **6/6**, PGX vs KLENT **4/4**. Lượt đầu KLENT chỉ 4/6. Không che khác biệt này: khởi tạo Keras trong source upstream chưa được seed toàn bộ bằng config.seed; train mới có thể cho kết quả khác. Muốn phát lại đúng checkpoint lượt đầu, dùng limited_20261117_train thay vì train mới. Warm cache và trạng thái máy cũng làm wall time khác.

PGX pretrained Hex: 7.335.180 byte (khoảng 7,3 MB), 1.824.856 tham số, 6 block × 128 channel. Native source v2.5.0 đã pin, loader khớp code cài, checkpoint hash kiểm trước/sau. Chỉ thêm 3 dependency nhỏ vào runtime riêng. Source PGX và KLENT không sửa; các wrapper và bridge được công khai.

Cùng project Hex 11×11 swap, cùng seed/opening schedule và đổi bên cho hai lượt vs random, greedy policy không search. KLENT là model vừa train 256 simulator evaluations; PGX là model đã pretrain từ trước với chi phí không tương đương. Vì vậy kết quả chỉ cho thấy đường chạy hoạt động. Bootstrap CI từ 2–3 pair có thể suy biến và không đủ làm bằng chứng thống kê sức mạnh. Thời gian inference cũng chịu ảnh hưởng adapter/framework/Keras-vs-Haiku, không tự chứng minh thuật toán nào nhanh hơn.

## Vì sao không chạy toàn bộ 52 mục

52 mục không đồng nghĩa 52 thuật toán độc lập có thể train trên cùng 16 game. Có descriptor kiến trúc, ablation trùng công việc, đối thủ không train, framework chưa chọn thuật toán, source sai và game chưa hỗ trợ. Lưới 52 × 16 × 5 chỉ là 4.160 ô ứng viên, không phải 4.160 run sẵn chạy.

Riêng 12 backbone × 4 pipeline × 16 game × 5 seed đã là **3.840 lần huấn luyện**. Chưa tính native-method candidates 15 × 16 × 5 = 1.200 ô, ablation thêm, tuning và final-test. Transfer 8 cơ chế × 240 hướng × 5 seed = 9.600 pair-seed cases, mỗi case nhiều nhánh; có thể cache nguồn/scratch hợp lệ nhưng không coi mọi case đều tương thích.

| Giả định thời gian một run training | 3.840 run nối tiếp | Ngày 24h liên tục |
|---|---:|---:|
| 5 phút (giả định) | 320 giờ | 13.3 ngày |
| 30 phút (giả định) | 1920 giờ | 80.0 ngày |
| 120 phút (giả định) | 7680 giờ | 320.0 ngày |

Đây là phân tích độ nhạy theo giả định, không phải ước lượng tốc độ paper hay cam kết lịch hoàn thành. Nếu giới hạn toàn bộ training grid vào 2 giờ thì mỗi run chỉ được khoảng 1,875 giây, chưa đủ cả load/compile của một baseline. Đo thêm representative pilot và tổng chi phí fitness/search/tuning mới có thể dự báo cho từng run thật.

KLENT mặc định selfplay 1024 × 2048 tạo riêng buffer policy 2.097.152 × 122 × 4 byte, khoảng 0,95 GiB; chưa tính observation, activation, optimizer và compile workspace. Không kết luận từ pilot RAM dưới 1 GiB rằng cấu hình gốc an toàn trên RAM 16 GiB. C1 weights khoảng 8 GB gần hết phần đĩa còn trống, chưa kể runtime/KV/optimizer. Search-based AlphaZero/MuZero, meta-RL và population-transfer lớn đều vượt phạm vi pilot về compute hoặc công tích hợp.

## Danh sách giữ và hoãn

Giữ **12 mục ưu tiên**: ProjectHGNN, HGNNStandard, MLP, HGNN_Supervised, HGNN_SAC, HGNN_Evolution, HGNN_Full, KLENT, PGXCheckpoint, Random, Untrained, UCT. Trong số này chỉ KLENT và PGXCheckpoint được triển khai/chạy thật trong đợt này. ProjectHGNN là tham chiếu kiến trúc, bốn HGNN arms đo đóng góp pipeline; không tính chúng thành các workload độc lập trùng nhau. MLP/HGNNStandard làm đối chứng cấu trúc, random/untrained để sanity, UCT là một search control có cap.

40 mục được chuyển sang `Deferred/<ID>/pseudocode`, không xóa hồ sơ. Lý do hoãn không chỉ compute: một số nhẹ nhưng trùng lặp, cần game chưa có hoặc chưa đúng nguồn. Chưa đo thì RAM/thời gian được ghi chưa biết, không bịa số.

| Baseline | Quyết định | Đánh giá chi phí | Lý do |
|---|---|---|---|
| ProjectHGNN | Giữ ưu tiên | Thấp đến trung bình với mạng nhỏ; phụ thuộc pipeline/budget, chưa có phép đo riêng. | Giữ tham chiếu kiến trúc dự án, HGNN chuẩn và một backbone MLP đơn giản. Không tính descriptor ProjectHGNN thành một lần train bổ sung. |
| HGNNStandard | Giữ ưu tiên | Thấp đến trung bình với mạng nhỏ; phụ thuộc pipeline/budget, chưa có phép đo riêng. | Giữ tham chiếu kiến trúc dự án, HGNN chuẩn và một backbone MLP đơn giản. Không tính descriptor ProjectHGNN thành một lần train bổ sung. |
| MLP | Giữ ưu tiên | Thấp đến trung bình với mạng nhỏ; phụ thuộc pipeline/budget, chưa có phép đo riêng. | Giữ tham chiếu kiến trúc dự án, HGNN chuẩn và một backbone MLP đơn giản. Không tính descriptor ProjectHGNN thành một lần train bổ sung. |
| GNN | Hoãn | Thấp đến cao tùy backbone/batch; chưa đo. Tuning và dependency thêm làm tăng số thử nghiệm. | Hoãn backbone bổ sung để giữ MLP/HGNN chuẩn/dự án trước; không kết luận backbone này kém hoặc chắc chắn đắt. |
| GAT | Hoãn | Thấp đến cao tùy backbone/batch; chưa đo. Tuning và dependency thêm làm tăng số thử nghiệm. | Hoãn backbone bổ sung để giữ MLP/HGNN chuẩn/dự án trước; không kết luận backbone này kém hoặc chắc chắn đắt. |
| HyperSAGE | Hoãn | Thấp đến cao tùy backbone/batch; chưa đo. Tuning và dependency thêm làm tăng số thử nghiệm. | Hoãn backbone bổ sung để giữ MLP/HGNN chuẩn/dự án trước; không kết luận backbone này kém hoặc chắc chắn đắt. |
| AllSet | Hoãn | Thấp đến cao tùy backbone/batch; chưa đo. Tuning và dependency thêm làm tăng số thử nghiệm. | Hoãn backbone bổ sung để giữ MLP/HGNN chuẩn/dự án trước; không kết luận backbone này kém hoặc chắc chắn đắt. |
| DPHGNN | Hoãn | Thấp đến cao tùy backbone/batch; chưa đo. Tuning và dependency thêm làm tăng số thử nghiệm. | Hoãn backbone bổ sung để giữ MLP/HGNN chuẩn/dự án trước; không kết luận backbone này kém hoặc chắc chắn đắt. |
| WHNN | Hoãn | Thấp đến cao tùy backbone/batch; chưa đo. Tuning và dependency thêm làm tăng số thử nghiệm. | Hoãn backbone bổ sung để giữ MLP/HGNN chuẩn/dự án trước; không kết luận backbone này kém hoặc chắc chắn đắt. |
| HyperSAGNN | Hoãn | Thấp đến cao tùy backbone/batch; chưa đo. Tuning và dependency thêm làm tăng số thử nghiệm. | Hoãn backbone bổ sung để giữ MLP/HGNN chuẩn/dự án trước; không kết luận backbone này kém hoặc chắc chắn đắt. |
| DHNE | Hoãn | Thấp đến cao tùy backbone/batch; chưa đo. Tuning và dependency thêm làm tăng số thử nghiệm. | Hoãn backbone bổ sung để giữ MLP/HGNN chuẩn/dự án trước; không kết luận backbone này kém hoặc chắc chắn đắt. |
| AlphaZeroBackbone | Hoãn | Thấp đến cao tùy backbone/batch; chưa đo. Tuning và dependency thêm làm tăng số thử nghiệm. | Hoãn backbone bổ sung để giữ MLP/HGNN chuẩn/dự án trước; không kết luận backbone này kém hoặc chắc chắn đắt. |
| HGNN_Supervised | Giữ ưu tiên | Trung bình; EA tăng số fitness games. Chưa đo nhánh này trong đợt hiện tại. | Đối chứng thiết yếu để tách đóng góp supervised, SAC và tiến hóa. Giữ thiết kế, không train trong pilot 2 giờ. |
| HGNN_SAC | Giữ ưu tiên | Trung bình; EA tăng số fitness games. Chưa đo nhánh này trong đợt hiện tại. | Đối chứng thiết yếu để tách đóng góp supervised, SAC và tiến hóa. Giữ thiết kế, không train trong pilot 2 giờ. |
| HGNN_Evolution | Giữ ưu tiên | Trung bình; EA tăng số fitness games. Chưa đo nhánh này trong đợt hiện tại. | Đối chứng thiết yếu để tách đóng góp supervised, SAC và tiến hóa. Giữ thiết kế, không train trong pilot 2 giờ. |
| HGNN_Full | Giữ ưu tiên | Trung bình; EA tăng số fitness games. Chưa đo nhánh này trong đợt hiện tại. | Đối chứng thiết yếu để tách đóng góp supervised, SAC và tiến hóa. Giữ thiết kế, không train trong pilot 2 giờ. |
| HGNN_NoCrossover | Hoãn | Thêm full training runs trên mỗi game/seed và chi phí fitness. | Hoãn operator ablation đến khi full so với SAC cho tín hiệu hoặc operator là đóng góp chính. |
| HGNN_MutationVariant | Hoãn | Thêm full training runs trên mỗi game/seed và chi phí fitness. | Hoãn operator ablation đến khi full so với SAC cho tín hiệu hoặc operator là đóng góp chính. |
| KLENT | Giữ ưu tiên | Đo trực tiếp trong pilot Hex; xem resources.json | Có implementation/nguồn tương thích Hex. Dùng làm hai baseline chạy thử trong giới hạn 2 giờ. |
| AlphaZero | Hoãn | Cao nếu train đầy đủ: nhiều search rollouts/self-play; C++/JNI/GDL hoặc learned dynamics làm tăng tích hợp. | Hoãn search-based training và stack phức tạp; PGX policy checkpoint cho đối thủ đã học sẵn trên Hex trước. |
| Polygames | Hoãn | Cao nếu train đầy đủ: nhiều search rollouts/self-play; C++/JNI/GDL hoặc learned dynamics làm tăng tích hợp. | Hoãn search-based training và stack phức tạp; PGX policy checkpoint cho đối thủ đã học sẵn trên Hex trước. |
| GeneralisedAlphaZero | Hoãn | Cao nếu train đầy đủ: nhiều search rollouts/self-play; C++/JNI/GDL hoặc learned dynamics làm tăng tích hợp. | Hoãn search-based training và stack phức tạp; PGX policy checkpoint cho đối thủ đã học sẵn trên Hex trước. |
| MuZero | Hoãn | Cao nếu train đầy đủ: nhiều search rollouts/self-play; C++/JNI/GDL hoặc learned dynamics làm tăng tích hợp. | Hoãn search-based training và stack phức tạp; PGX policy checkpoint cho đối thủ đã học sẵn trên Hex trước. |
| GumbelMuZero | Hoãn | Cao nếu train đầy đủ: nhiều search rollouts/self-play; C++/JNI/GDL hoặc learned dynamics làm tăng tích hợp. | Hoãn search-based training và stack phức tạp; PGX policy checkpoint cho đối thủ đã học sẵn trên Hex trước. |
| PPO | Hoãn | Thấp đến cao tùy backbone/batch; chưa đo. Tuning và dependency thêm làm tăng số thử nghiệm. | Hoãn backbone bổ sung để giữ MLP/HGNN chuẩn/dự án trước; không kết luận backbone này kém hoặc chắc chắn đắt. |
| DQN | Hoãn | Thấp đến cao tùy backbone/batch; chưa đo. Tuning và dependency thêm làm tăng số thử nghiệm. | Hoãn backbone bổ sung để giữ MLP/HGNN chuẩn/dự án trước; không kết luận backbone này kém hoặc chắc chắn đắt. |
| TRPOAlphaZero | Hoãn | Cao nếu train đầy đủ: nhiều search rollouts/self-play; C++/JNI/GDL hoặc learned dynamics làm tăng tích hợp. | Hoãn search-based training và stack phức tạp; PGX policy checkpoint cho đối thủ đã học sẵn trên Hex trước. |
| GumbelAlphaZero | Hoãn | Cao nếu train đầy đủ: nhiều search rollouts/self-play; C++/JNI/GDL hoặc learned dynamics làm tăng tích hợp. | Hoãn search-based training và stack phức tạp; PGX policy checkpoint cho đối thủ đã học sẵn trên Hex trước. |
| ERL | Hoãn | Cao về tích hợp hoặc số population evaluations; TD3/PDERL/ERL cần kiểm adaptation continuous→discrete. | Hoãn vì trùng câu hỏi EA/RL đã có ablation dự án và chưa có board-game adaptation được kiểm chứng. |
| PDERL | Hoãn | Cao về tích hợp hoặc số population evaluations; TD3/PDERL/ERL cần kiểm adaptation continuous→discrete. | Hoãn vì trùng câu hỏi EA/RL đã có ablation dự án và chưa có board-game adaptation được kiểm chứng. |
| EPO | Hoãn | Cao về tích hợp hoặc số population evaluations; TD3/PDERL/ERL cần kiểm adaptation continuous→discrete. | Hoãn vì trùng câu hỏi EA/RL đã có ablation dự án và chưa có board-game adaptation được kiểm chứng. |
| TD3 | Hoãn | Cao về tích hợp hoặc số population evaluations; TD3/PDERL/ERL cần kiểm adaptation continuous→discrete. | Hoãn vì trùng câu hỏi EA/RL đã có ablation dự án và chưa có board-game adaptation được kiểm chứng. |
| EvoRL | Hoãn | Cao về tích hợp hoặc số population evaluations; TD3/PDERL/ERL cần kiểm adaptation continuous→discrete. | Hoãn vì trùng câu hỏi EA/RL đã có ablation dự án và chưa có board-game adaptation được kiểm chứng. |
| TransferPolygames | Hoãn | Tăng theo source→target, nhiều checkpoint/arms và thử task; nhiều mục chưa tương thích/source chưa xác minh. | Hoãn transfer/meta-RL/transforms trong pilot. HyperFM thiếu source đúng; Dragonchess/STRIPS thiếu task mapping. |
| GRUSM_ESP | Hoãn | Tăng theo source→target, nhiều checkpoint/arms và thử task; nhiều mục chưa tương thích/source chưa xác minh. | Hoãn transfer/meta-RL/transforms trong pilot. HyperFM thiếu source đúng; Dragonchess/STRIPS thiếu task mapping. |
| AMAGO2 | Hoãn | Tăng theo source→target, nhiều checkpoint/arms và thử task; nhiều mục chưa tương thích/source chưa xác minh. | Hoãn transfer/meta-RL/transforms trong pilot. HyperFM thiếu source đúng; Dragonchess/STRIPS thiếu task mapping. |
| Net2Net | Hoãn | Tăng theo source→target, nhiều checkpoint/arms và thử task; nhiều mục chưa tương thích/source chưa xác minh. | Hoãn transfer/meta-RL/transforms trong pilot. HyperFM thiếu source đúng; Dragonchess/STRIPS thiếu task mapping. |
| NetworkMorphism | Hoãn | Tăng theo source→target, nhiều checkpoint/arms và thử task; nhiều mục chưa tương thích/source chưa xác minh. | Hoãn transfer/meta-RL/transforms trong pilot. HyperFM thiếu source đúng; Dragonchess/STRIPS thiếu task mapping. |
| STRIPS_HGN | Hoãn | Tăng theo source→target, nhiều checkpoint/arms và thử task; nhiều mục chưa tương thích/source chưa xác minh. | Hoãn transfer/meta-RL/transforms trong pilot. HyperFM thiếu source đúng; Dragonchess/STRIPS thiếu task mapping. |
| HyperFM | Hoãn | Tăng theo source→target, nhiều checkpoint/arms và thử task; nhiều mục chưa tương thích/source chưa xác minh. | Hoãn transfer/meta-RL/transforms trong pilot. HyperFM thiếu source đúng; Dragonchess/STRIPS thiếu task mapping. |
| Dragonchess_CMAES | Hoãn | Tăng theo source→target, nhiều checkpoint/arms và thử task; nhiều mục chưa tương thích/source chưa xác minh. | Hoãn transfer/meta-RL/transforms trong pilot. HyperFM thiếu source đúng; Dragonchess/STRIPS thiếu task mapping. |
| Random | Giữ ưu tiên | Không train; inference nhẹ, nhưng match rollout vẫn có chi phí. | Sanity/calibration cần thiết. Không dùng làm bằng chứng chính về sức mạnh. |
| Untrained | Giữ ưu tiên | Không train; inference nhẹ, nhưng match rollout vẫn có chi phí. | Sanity/calibration cần thiết. Không dùng làm bằng chứng chính về sức mạnh. |
| Heuristic | Hoãn | Training có thể bằng 0 nhưng thêm heuristic/engine adapters; search chi phí theo nhánh. MCTS có thể trùng UCT. | Giữ một UCT và hai đối thủ neural trước. Hoãn do phạm vi/tích hợp/trùng lặp, không khẳng định tất cả đều tốn compute. |
| Minimax | Hoãn | Training có thể bằng 0 nhưng thêm heuristic/engine adapters; search chi phí theo nhánh. MCTS có thể trùng UCT. | Giữ một UCT và hai đối thủ neural trước. Hoãn do phạm vi/tích hợp/trùng lặp, không khẳng định tất cả đều tốn compute. |
| UCT | Giữ ưu tiên | Search CPU có thể tốn thời gian; phải giới hạn node hoặc thời gian mỗi nước. | Giữ một đối thủ search tổng quát. Chưa có implementation UCT riêng trong thư mục này, không chạy trong pilot. |
| MCTS | Hoãn | Training có thể bằng 0 nhưng thêm heuristic/engine adapters; search chi phí theo nhánh. MCTS có thể trùng UCT. | Giữ một UCT và hai đối thủ neural trước. Hoãn do phạm vi/tích hợp/trùng lặp, không khẳng định tất cả đều tốn compute. |
| Engine | Hoãn | Training có thể bằng 0 nhưng thêm heuristic/engine adapters; search chi phí theo nhánh. MCTS có thể trùng UCT. | Giữ một UCT và hai đối thủ neural trước. Hoãn do phạm vi/tích hợp/trùng lặp, không khẳng định tất cả đều tốn compute. |
| PGXCheckpoint | Giữ ưu tiên | Đo trực tiếp trong pilot Hex; xem resources.json | Có implementation/nguồn tương thích Hex. Dùng làm hai baseline chạy thử trong giới hạn 2 giờ. |
| AlphaZeroGeneralCheckpoint | Hoãn | Có thể nhẹ khi inference; cần xác minh nguồn/game/checkpoint. Othello chưa có môi trường dự án. | PGXCheckpoint bao phủ nhu cầu đối thủ pretrained cùng Hex. Hoãn mục generic/game chưa tương thích. |
| PublicCheckpoint | Hoãn | Có thể nhẹ khi inference; cần xác minh nguồn/game/checkpoint. Othello chưa có môi trường dự án. | PGXCheckpoint bao phủ nhu cầu đối thủ pretrained cùng Hex. Hoãn mục generic/game chưa tương thích. |
| C1 | Hoãn | Khoảng 8,045 GB weights chưa tính runtime/KV cache; đĩa còn khoảng 10 GiB. Fine-tune native cần tài nguyên khác Mac CPU. | Hoãn do footprint, độ trễ LLM và game chỉ Chess; không phù hợp pilot Hex và dự trữ đĩa. |

## Đợt sau nếu có thêm tài nguyên

Không nằm trong giới hạn 2 giờ đã chốt. Một kế hoạch nhỏ hơn: 3 backbone ProjectHGNN/HGNNStandard/MLP × 4 pipeline × 2 game Hex/Qubic × 3 seed = 72 training runs, kèm tuning và final-test riêng. Đo representative pilot trước khi cấp thời gian, không mặc định 72 run có thể xong trong 2 giờ. Chỉ thêm AllSet/GAT hoặc crossover ablation sau khi có câu hỏi và thời gian rõ.

## Tự chạy lại

Xem [RUN_TWO_BASELINES.md](RUN_TWO_BASELINES.md). Lệnh điều phối có hard timeout tổng:

```sh
"Baseline_Model/runtime/venv/bin/python" "Baseline_Model/run_limited.py" --budget-seconds 7200
```

Lưu run mới có timestamp, không ghi đè kết quả. Đọc `measurements.json` và raw resources.json/games.jsonl để truy vết các số trong báo cáo.
