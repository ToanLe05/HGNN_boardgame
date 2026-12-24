# General Game Playing Hyper-Agents for Ludii

Mã nguồn khóa tại `ca62e10c55e7150186c19612d169802ecc7bdc27`. [Repo công khai của tác giả](https://github.com/thom1135/ludii-hyper-agents)

- `prepare` lấy các script, bốn CSV đầu vào, mã Java và thư viện Java trong repo. Binary thí nghiệm đóng gói sẵn chứa mô hình được bỏ qua, PMML được fit từ đầu.
- `train` dùng `CreatePMMLs.py` của tác giả, 150 cây mỗi hồi quy, seed 69 và pipeline tính năng gốc. Dùng `requirements.txt` trong thư mục này để dựng Python 3.12 riêng. Scikit-learn 1.6.1 vẫn giữ nguyên. Bộ xuất PMML dùng 0.133.1. Bản 0.109.0 trong repo từ chối mô hình 1.6.1, còn bản 0.118.0 đã hết hạn theo kiểm tra runtime. Nếu giảm số cây, kết quả được ghi rõ trong protocol.
- `evaluate` biên dịch `HyperAgentFactory`, `EvalHyperAgents`, `EvalAgentGameSet` và các agent gốc trên Ludii 1.3.12. Giữ logic chọn heuristic, budget mỗi lượt, cơ chế bỏ phiếu và UCT đối chứng. Adapter của dự án chỉ thay sink MySQL bằng CSV. Mặc định dùng roster từ nguồn, 50 ván mỗi game/agent, một giây mỗi lượt, giới hạn 1000 lượt. Có thể đưa một tập con để kiểm tra nhanh. Cần Java 21 và `javac`, hoặc bổ sung đường dẫn ECJ cho runner.

Notebook ở thư mục cha. Output chính gồm `sources.json`, hai PMML đã fit và `report.json` của đánh giá.

[Changelog hỗ trợ Scikit-learn 1.6](https://github.com/jpmml/sklearn2pmml/blob/master/NEWS.md#01180)

## Dữ liệu và đối chiếu với bài

Snapshot công khai fit trên 649 game có nhãn sub-agent và 910 game có nhãn heuristic sau khi ghép tính năng. Tập đánh giá trong mã có 50 game. Có 17 tên trùng trực tiếp giữa tập fit heuristic và tập đánh giá. Chuẩn hóa cả cách viết dấu câu cho thấy 20 tên trùng, nên chế độ loại game đánh giá giữ lại 890 game heuristic. Bài báo ghi 460 game cho bộ dự đoán sub-agent. Lịch sử công khai của hai CSV không cung cấp tập 460 game chính xác.

Gọi `train(..., exclude_eval_games=False)` để chạy nguyên recipe của snapshot. Notebook mặc định đặt `exclude_eval_games=True` để loại game đánh giá khỏi cả hai mô hình. Có thể cung cấp một file tên game, mỗi dòng một tên, qua `agent_training_list` nếu có danh mục train của thí nghiệm. `fit_inputs.json` ghi số mẫu, cột nhãn và các tên trùng sau lọc. Các khác biệt về dataset ảnh hưởng khả năng tái lập số liệu trong bài.
