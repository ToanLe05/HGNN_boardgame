# Tái lập phương pháp của ba bài báo

[Notebook điều phối](Self_Play_Paper_Reproduction_All_Games.ipynb) in cấu hình mặc định. Chọn tác vụ trong cell RUN để chạy từng mô hình. SMOKE dùng ngân sách nhỏ và đầu ra có dấu thời gian. [Notebook pipeline dự án](Paper_Architectures/Self_Play_Paper_Architectures_All_Games.ipynb) dùng cùng kiến trúc với một phương pháp huấn luyện khác.

| Thư mục | Thành phần được giữ theo bài | Giới hạn tái lập |
|---|---|---|
| [Polygames_Transfer_Reproduction](Polygames_Transfer_Reproduction/README.md) | DNN gốc, Ludii 1.1.6, AlphaZero/MCTS, ánh xạ kênh, scratch, zero-shot, fine-tune và đối chứng gấp đôi ngân sách tùy chọn | Cần build Polygames C++/JNI. Ngân sách bài báo cần tám GPU mỗi run. Thiết lập một cặp bất kỳ từ các tùy chọn game của Ludii. |
| [Ludii_Hyper_Agents_Reproduction](Ludii_Hyper_Agents_Reproduction/README.md) | Dataset và RF/PMML gốc, Ludii 1.3.12, năm sub-agent, tập game và ngân sách eval từ mã tác giả | Snapshot có 649 game fit agent thay vì 460 game ghi trong bài. Notebook mặc định loại các game đánh giá khỏi dữ liệu fit. Kết quả ghi bằng CSV cục bộ. |
| [Dragonfish_CMAES_Reproduction](Dragonfish_CMAES_Reproduction/README.md) | Bộ đánh giá 25 hệ số, engine lịch sử, CMA-ES, dò alpha-beta, tám tác nhân và Swiss 50 vòng và cập nhật Elo theo mô tả | Bài không ghi đủ seed và ngân sách CMA-ES. Mã công khai có khác biệt về vật chất, mục tiêu và lượt Scarlet nên có hai chế độ được ghi rõ. |

Các quy trình fit luôn tạo tham số tại chỗ. File notebook chỉ chứa cấu hình và lệnh điều phối, không nhúng checkpoint. Để đọc các lựa chọn thư mục, đầu ra và môi trường cần dùng, xem README của từng mô hình.
