# Đối chiếu baseline với danh mục bài báo — 19/11/2026

Phạm vi: đọc hai sheet “Nghiên cứu liên quan” và “Thí nghiệm” của workbook hiện tại; đối chiếu manifest, README và sự hiện diện của payload trên máy. Không sửa workbook, model, kế hoạch hoặc kết quả cũ. Báo cáo này là kết quả audit mới.

Sheet nghiên cứu có 51 mục tài liệu, gồm hai blog; 23 mục được đánh In Related Work=1. Sheet thí nghiệm có 52 descriptor, không đồng nghĩa 52 model đã tải. Có 7 instance thực thi/payload được xác nhận hiện diện, thuộc 6 descriptor. 38/52 ô nguồn S7:S58 vẫn ghi “Chưa xác minh nguồn riêng”; có repo URL cũng chưa đủ chứng minh đúng paper/checkpoint.

## Những model thực sự đang có

| Model/instance | Dòng Thí nghiệm | Liên kết với danh mục | Cách diễn giải đúng |
|---|---:|---|---|
| KLENT Hex | 7 | Bài ở dòng 40, arXiv 2602.10894 | Code tác giả; sheet v1, repo ICML/v2; weights hiện tại là tự train ngắn. |
| PGX Hex và PGX Go | 8 | Bài dòng 40 dùng PGX ở phụ lục E/F.1 | Nguồn đối chứng liên quan; chưa xác minh trùng checkpoint/search protocol. Go vẫn khác luật project. |
| AlphaZero General Othello | 48 | Repo được bài dòng 40 dùng ở F.2 | Paper dùng 8×8; máy có 6×6. Có liên hệ, chưa tái lập đúng benchmark. |
| ProjectHGNN Chess | 9 | Dựa nền tảng HGNN, dòng 17 | Mô hình riêng của dự án, không phải agent tác giả bài HGNN cung cấp. |
| Sunfish NNUE Chess | 49 (PublicCheckpoint) | Không tìm thấy paper gốc tương ứng trong danh mục | Đối thủ bổ sung/kiểm tra pipeline, không làm baseline chính mang nhãn “từ các paper đã tổng hợp”. |
| Fairy-Stockfish 14 HCE Xiangqi | 47 (Engine) | Không tìm thấy paper gốc tương ứng trong danh mục | Stockfish-inspired trong bài Dragonchess không xác nhận implementation Fairy-Stockfish/Xiangqi này. |

Trong 7 instance: 4 có mối liên hệ nguồn trực tiếp hoặc được bài chọn dùng, 2 là đối thủ ngoài danh mục, 1 là tham chiếu dự án. Đây là phân loại provenance, không phải số bản đã tái lập kết quả paper. Các lượt chạy cũ vẫn là evidence kỹ thuật; không nâng chúng thành so sánh paper chỉ từ tên thuật toán.

## Kiểm tra nguồn gốc và các sai khác quan trọng

- KLENT: cùng arXiv 2602.10894. v1 trong Excel có tên Resource-Efficient Model-Free Reinforcement Learning for Board Games; repo tác giả công bố cho v2/ICML với tên Revisiting Regularized Policy Optimization for Stable and Efficient Reinforcement Learning in Two-Player Games. Cần khóa version khi tuyên bố reproduction.
- PGX có paper riêng năm 2023 nhưng chưa có dòng paper riêng trong sheet. Quan hệ hiện tại đi qua bài KLENT. Native example và public checkpoint không tự chứng minh recipe lịch sử giống thí nghiệm tác giả.
- AlphaZero General có repo đúng được dẫn nhưng payload khác: paper nêu checkpoint Othello 8×8; máy dùng 6x100x25_best.pth.tar. Còn có khác biệt hòa/luật đã ghi ở MODIFICATIONS.md.
- Sunfish và Fairy-Stockfish được chọn vì game/tài nguyên trong lượt trước, không vì đã ánh xạ vào danh mục tài liệu. Việc gọi chúng là hai baseline ưu tiên từ paper đã tổng hợp sẽ sai.

## Ánh xạ đủ 52 descriptor

Nhóm A chỉ xác nhận tên phương pháp khớp một bài trong sheet; không xác nhận đã tải code đúng, đã có trọng số chơi cờ hay đã tái lập paper. Các encoder, framework, phép biến đổi mạng và heuristic planning phải phân biệt với tác nhân chơi cờ hoàn chỉnh. Với nhóm chưa triển khai, đây là mapping phương pháp, không phải audit thực thi một source chưa có.

| Nhóm | Ý nghĩa | Số mục |
|---|---|---:|
| A | Tên phương pháp/framework khớp một bài trong danh mục | 24 |
| B | Thuật toán/đối thủ được bài trong danh mục sử dụng để so sánh | 11 |
| C | Mô hình, ablation hoặc control do dự án thiết kế | 9 |
| D | Liên hệ họ phương pháp, chưa định danh đúng một phương pháp gốc | 3 |
| E | Đối thủ tổng quát chưa pin paper/implementation cụ thể | 3 |
| F | Implementation đã chọn ngoài danh mục bài báo hiện tại | 2 |

Trong 24 mục A, 15 gắn tới các bài đang được đánh In Related Work=1. Nếu ưu tiên phần Related Work đã chọn, nên bắt đầu từ 15 mục đó; những mục khác vẫn có bài trong toàn bộ sheet nhưng chưa được chọn vào phần viết.

### A. Tên phương pháp/framework khớp một bài trong danh mục

| Dòng Thí nghiệm | Baseline/ID | Dòng Nghiên cứu liên quan | In Related Work | Nhận định |
|---:|---|---|:---:|---|
| 7 | KLENT | [40](https://arxiv.org/abs/2602.10894v1): 2026Feb_Resource-Efficient Model-Free Reinforcement Learning for Board Games | 1 | Source tác giả đã có; link sheet v1, repo ICML/v2 cùng arXiv ID. |
| 10 | HGNNStandard | [17](https://arxiv.org/pdf/1809.09401): 2019Feb_Hypergraph Neural Networks | 1 | Paper encoder/embedding, không phải checkpoint chơi cờ; cần ghi adapted backbone. |
| 22 | GAT | [16](https://arxiv.org/pdf/1710.10903): 2018Feb_GRAPH ATTENTION NETWORKS | 0 | Paper encoder/embedding, không phải checkpoint chơi cờ; cần ghi adapted backbone. |
| 23 | HyperSAGE | [4](https://arxiv.org/pdf/2010.04558): 2020Oct_HyperSAGE: Generalizing Inductive Representation Learning on Hypergraphs | 1 | Paper encoder/embedding, không phải checkpoint chơi cờ; cần ghi adapted backbone. |
| 24 | AllSet | [5](https://arxiv.org/pdf/2106.13264): 2022Mar_You Are AllSet: A Multiset Learning Framework for Hypergraph Neural Networks | 1 | Paper encoder/embedding, không phải checkpoint chơi cờ; cần ghi adapted backbone. |
| 25 | DPHGNN | [6](https://arxiv.org/pdf/2405.16616): 2024May_DPHGNN: A Dual Perspective Hypergraph Neural Networks | 0 | Paper encoder/embedding, không phải checkpoint chơi cờ; cần ghi adapted backbone. |
| 26 | WHNN | [7](https://arxiv.org/pdf/2506.09682): 2025Lun_Wasserstein Hypergraph Neural Network | 0 | Paper encoder/embedding, không phải checkpoint chơi cờ; cần ghi adapted backbone. |
| 27 | HyperSAGNN | [3](https://arxiv.org/pdf/1911.02613): 2019Nov_Hyper-SAGNN: A Self-Attention Based Graph Neural Network for Hypergraphs | 0 | Paper encoder/embedding, không phải checkpoint chơi cờ; cần ghi adapted backbone. |
| 28 | DHNE | [2](https://arxiv.org/pdf/1711.10146): 2018Jan_Structural Deep Embedding for Hyper-Networks | 0 | Paper encoder/embedding, không phải checkpoint chơi cờ; cần ghi adapted backbone. |
| 31 | Polygames | [39](https://arxiv.org/abs/2101.09562): 2021Jan_Deep learning for general game playing with Ludii and Polygames | 1 | Định danh phương pháp khớp bài; chưa mặc định đã có implementation/paper checkpoint. |
| 32 | GeneralisedAlphaZero | [37](https://cdn.aaai.org/ojs/5533/5533-13-8758-1-10-20200512.pdf): 2020Dec_Deep Reinforcement Learning for General Game Playing | 1 | Khớp bài Goldwaser–Thielscher năm 2020 dòng 37, không phải link video-game dòng 35. |
| 33 | MuZero | [36](https://arxiv.org/abs/1911.08265): 2019Nov_Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model | 1 | Định danh phương pháp khớp bài; chưa mặc định đã có implementation/paper checkpoint. |
| 40 | PDERL | [46](https://arxiv.org/abs/1906.09807): 2019Jun_Proximal Distilled Evolutionary Reinforcement Learning | 1 | Định danh phương pháp khớp bài; chưa mặc định đã có implementation/paper checkpoint. |
| 41 | EPO | [52](https://arxiv.org/abs/2504.12568): 2025Apr_Evolutionary Policy Optimization | 1 | Định danh phương pháp khớp bài; chưa mặc định đã có implementation/paper checkpoint. |
| 43 | EvoRL | [23](https://arxiv.org/abs/2501.15129): 2025Jan_EvoRL: A GPU-accelerated Framework for Evolutionary Reinforcement Learning | 1 | Framework chứa nhiều thuật toán, không phải một agent độc lập. |
| 50 | C1 | [33](https://arxiv.org/abs/2603.20510): 2026Jun_Grounded Chess Reasoning in Language Models via Master Distillation | 0 | Định danh phương pháp khớp bài; chưa mặc định đã có implementation/paper checkpoint. |
| 51 | TransferPolygames | [10](https://matthewstephenson.info/papers/Towards%20a%20General%20Transfer%20Approach%20for%20Policy-Value%20Networks.pdf): 2023Dec_Towards a General Transfer Approach for Policy-Value Networks | 1 | Định danh phương pháp khớp bài; chưa mặc định đã có implementation/paper checkpoint. |
| 52 | GRUSM_ESP | [9](https://arxiv.org/abs/1512.01537): 2015Dec_Reuse of Neural Modules for General Video Game Playing | 1 | Định danh phương pháp khớp bài; chưa mặc định đã có implementation/paper checkpoint. |
| 53 | AMAGO2 | [11](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f40d2612d0b3b6f6c2a77da21b1067f-Paper-Conference.pdf): 2024Nov_AMAGO-2: Breaking the Multi-Task Barrier in Meta-Reinforcement Learning with Transformers | 0 | Định danh phương pháp khớp bài; chưa mặc định đã có implementation/paper checkpoint. |
| 54 | Net2Net | [13](https://arxiv.org/pdf/1511.05641): 2016Apr_Net2Net: ACCELERATING LEARNING VIA KNOWLEDGE TRANSFER | 0 | Phép biến đổi mạng, không phải agent độc lập. |
| 55 | NetworkMorphism | [14](https://arxiv.org/pdf/1603.01670): 2016Mar_Network Morphism | 0 | Phép biến đổi mạng, không phải agent độc lập. |
| 56 | STRIPS_HGN | [26](https://arxiv.org/pdf/1911.13101): 2019_Learning Domain-Independent Planning Heuristics with Hypergraph Networks | 1 | Planning STRIPS, chưa có adversarial game mapping. |
| 57 | HyperFM | [8](https://arxiv.org/pdf/2503.01203): 2025Dev_Hypergraph Foundation Model | 1 | Tên phương pháp khớp; source đúng paper vẫn chưa xác minh, không dùng repo HYPER thay thế. |
| 58 | Dragonchess_CMAES | [12](https://arxiv.org/abs/2603.15297): 2026Mar_Evolutionary Transfer Learning for Dragonchess | 1 | Game Dragonchess chưa có trong dự án; không đồng nhất Fairy-Stockfish/Xiangqi. |

### B. Thuật toán/đối thủ được bài trong danh mục sử dụng để so sánh

| Dòng Thí nghiệm | Baseline/ID | Dòng Nghiên cứu liên quan | In Related Work | Nhận định |
|---:|---|---|:---:|---|
| 8 | PGXCheckpoint | [40](https://arxiv.org/abs/2602.10894v1) | 1 | PGX được dùng trong §F.1/E; chưa đối chiếu đúng checkpoint và protocol. |
| 16 | Random | [40](https://arxiv.org/abs/2602.10894v1) | 1 | Đối thủ sanity trong §F.2; không phải model học từ paper. |
| 18 | UCT | [37](https://cdn.aaai.org/ojs/5533/5533-13-8758-1-10-20200512.pdf) | 1 | Baseline so sánh của Generalised AlphaZero; cần pin rollout/search budget. |
| 30 | AlphaZero | [40](https://arxiv.org/abs/2602.10894v1) | 1 | Phương pháp đối chứng §5.1; chưa là code/checkpoint tác giả AlphaZero. |
| 35 | PPO | [40](https://arxiv.org/abs/2602.10894v1) | 1 | Phương pháp đối chứng §5.1. |
| 36 | DQN | [40](https://arxiv.org/abs/2602.10894v1) | 1 | Phương pháp đối chứng §5.1. |
| 37 | TRPOAlphaZero | [40](https://arxiv.org/abs/2602.10894v1) | 1 | Phương pháp đối chứng §5.1. |
| 38 | GumbelAlphaZero | [40](https://arxiv.org/abs/2602.10894v1) | 1 | Phương pháp đối chứng §5.1; exact dynamics. |
| 39 | ERL | [46](https://arxiv.org/abs/1906.09807) | 1 | PDERL so sánh với ERL; nguồn gốc ERL riêng chưa có dòng riêng. |
| 42 | TD3 | [46](https://arxiv.org/abs/1906.09807) | 1 | PDERL so sánh với TD3; task gốc continuous locomotion. |
| 48 | AlphaZeroGeneralCheckpoint | [40](https://arxiv.org/abs/2602.10894v1) | 1 | Repo được dùng ở §F.2; checkpoint paper là 8×8, trên máy là 6×6. |

### C. Mô hình, ablation hoặc control do dự án thiết kế

| Dòng Thí nghiệm | Baseline/ID | Dòng Nghiên cứu liên quan | In Related Work | Nhận định |
|---:|---|---|:---:|---|
| 9 | ProjectHGNN | [17](https://arxiv.org/pdf/1809.09401) | 1 | HGNN dự án; liên hệ nền tảng dòng 17, không là agent gốc của bài. |
| 11 | MLP | — | — | Đối chứng capacity/khởi tạo do dự án lựa chọn. |
| 12 | HGNN_Supervised | — | — | Ablation pipeline do dự án thiết kế, không gán thành model nguyên bản của một paper. |
| 13 | HGNN_SAC | — | — | Ablation pipeline do dự án thiết kế, không gán thành model nguyên bản của một paper. |
| 14 | HGNN_Evolution | — | — | Ablation pipeline do dự án thiết kế, không gán thành model nguyên bản của một paper. |
| 15 | HGNN_Full | — | — | Ablation pipeline do dự án thiết kế, không gán thành model nguyên bản của một paper. |
| 17 | Untrained | — | — | Đối chứng capacity/khởi tạo do dự án lựa chọn. |
| 19 | HGNN_NoCrossover | — | — | Ablation pipeline do dự án thiết kế, không gán thành model nguyên bản của một paper. |
| 20 | HGNN_MutationVariant | — | — | Ablation pipeline do dự án thiết kế, không gán thành model nguyên bản của một paper. |

### D. Liên hệ họ phương pháp, chưa định danh đúng một phương pháp gốc

| Dòng Thí nghiệm | Baseline/ID | Dòng Nghiên cứu liên quan | In Related Work | Nhận định |
|---:|---|---|:---:|---|
| 21 | GNN | — | — | Tên họ mô hình, chưa chọn GCN/GNN paper cụ thể. |
| 29 | AlphaZeroBackbone | — | — | Backbone điều chỉnh; không phải AlphaZero đầy đủ hoặc checkpoint paper. |
| 34 | GumbelMuZero | — | — | Liên quan họ MuZero, nhưng khác Gumbel AlphaZero trong bài KLENT. |

### E. Đối thủ tổng quát chưa pin paper/implementation cụ thể

| Dòng Thí nghiệm | Baseline/ID | Dòng Nghiên cứu liên quan | In Related Work | Nhận định |
|---:|---|---|:---:|---|
| 44 | Heuristic | — | — | Đối thủ/phương pháp tổng quát; thiếu định danh implementation và paper cụ thể. |
| 45 | Minimax | — | — | Đối thủ/phương pháp tổng quát; thiếu định danh implementation và paper cụ thể. |
| 46 | MCTS | — | — | Đối thủ/phương pháp tổng quát; thiếu định danh implementation và paper cụ thể. |

### F. Implementation đã chọn ngoài danh mục bài báo hiện tại

| Dòng Thí nghiệm | Baseline/ID | Dòng Nghiên cứu liên quan | In Related Work | Nhận định |
|---:|---|---|:---:|---|
| 47 | Engine | — | — | Hiện là Fairy-Stockfish 14 HCE/Xiangqi: không có ánh xạ paper gốc trong danh mục. |
| 49 | PublicCheckpoint | — | — | Hiện là Sunfish NNUE/Chess: không có ánh xạ paper gốc trong danh mục. |

## Các điểm cần làm rõ trong danh mục

1. GeneralisedAlphaZero phải trỏ dòng 37 (Goldwaser–Thielscher, AAAI 2020). Dòng 35 đang ghi tên gần giống nhưng link arXiv 1806.02448 thực tế là Deep Reinforcement Learning for General Video Game AI. Không coi hai bài này là một.
2. AlphaZeroES có ở dòng 51 nhưng chưa có descriptor riêng trong 52 baseline. Paper thực nghiệm single-agent; không tự đồng nhất nó với HGNN+EA hoặc dùng nguyên như agent đối kháng.
3. HGNNStandard, AllSet, HyperSAGE và các encoder cùng nhóm có paper phù hợp, nhưng để chơi cờ cần policy/value/action interface. Phải gọi đó là adapted backbone và ghi rõ phần thêm, không gọi là pretrained agent gốc.
4. EvoRL là framework, Net2Net/NetworkMorphism là phép biến đổi, STRIPS-HGN là heuristic planning. Có paper không đồng nghĩa tải về là đấu cờ được.
5. PDERL/ERL/TD3 có quan hệ paper rõ, nhưng nguyên bản PDERL đánh giá robot locomotion; EPO đánh giá Atari. Không ép continuous control sang game rời rạc rồi báo giữ nguyên phương pháp.
6. HyperFM có tên bài tương ứng nhưng repo/checkpoint đúng vẫn cần xác minh; không thay bằng một repo có tên gần giống.
7. C1 thuộc bài dòng 33, nhưng I33=0 và chưa có checkpoint trên máy. Nó có nguồn paper rõ hơn Sunfish cho câu hỏi nghiên cứu về model đã tổng hợp; tính khả thi tài nguyên phải đánh giá riêng, không tải chỉ để đủ số lượng.

## Thứ tự ưu tiên phù hợp yêu cầu hiện tại

1. Giữ KLENT làm đối chứng phương pháp hoàn chỉnh; giữ PGX làm anchor có nguồn liên hệ trong bài. Khóa version, đúng game/luật, checkpoint và search budget trước benchmark khoa học.
2. Đưa HGNNStandard, AllSet và HyperSAGE lên đầu danh sách đối chứng kiến trúc khi triển khai tiếp. Cùng incidence/features, policy/value head, dữ liệu và ngân sách; báo adaptation rõ.
3. Với câu hỏi đa game/chuyển game, ưu tiên Polygames và TransferPolygames theo các bài dòng 39 và 10. Cần audit implementation/checkpoint và rule mapping trước khi tải hoặc chạy.
4. EPO/PDERL giữ làm ứng viên cho câu hỏi tiến hóa–RL, có gate task/action compatibility. Không ưu tiên một framework GPU nặng chỉ vì có tên trong tài liệu.
5. Sunfish/Fairy-Stockfish tiếp tục là đối thủ phụ và evidence pipeline. Không cần xóa kết quả hợp lệ; không dùng chúng thay các baseline khoa học từ danh mục.

Chưa xác minh được một cặp checkpoint nhẹ, có sẵn, từ đúng các bài đã tổng hợp và chạy đúng hai game gốc ngoài Hex đồng thời. Không nên giải quyết bằng đổi game/luật hoặc lấy một engine ngoài danh mục rồi đổi nhãn. Audit này không tải thêm và không thay đổi quyết định tài nguyên đang có.

## Nguồn kiểm tra chính

- Workbook hiện tại: Nghiên cứu liên quan!B2:I52; Thí nghiệm!D7:T58.
- [KLENT v1 và phụ lục](https://arxiv.org/html/2602.10894v1), [KLENT v2](https://arxiv.org/abs/2602.10894v2), [repo tác giả](https://github.com/KazukiOhta/klent).
- [Generalised AlphaZero / AAAI 2020](https://cdn.aaai.org/ojs/5533/5533-13-8758-1-10-20200512.pdf), [link dòng 35 / GVGAI](https://arxiv.org/abs/1806.02448).
- [Ludii–Polygames](https://arxiv.org/abs/2101.09562), [Transfer policy-value](https://matthewstephenson.info/papers/Towards%20a%20General%20Transfer%20Approach%20for%20Policy-Value%20Networks.pdf).
- [PDERL](https://arxiv.org/abs/1906.09807), [EPO](https://arxiv.org/abs/2504.12568), [EvoRL](https://arxiv.org/abs/2501.15129), [AlphaZeroES](https://arxiv.org/abs/2406.08687), [C1](https://arxiv.org/abs/2603.20510).
- Manifest và README của KLENT, PGXCheckpoint, AlphaZeroGeneralCheckpoint, SunfishNNUE, FairyStockfishXiangqi; CHECKPOINT.json và native project checkpoint đã kiểm hiện diện. Không chạy lại training hoặc sửa source trong audit.

