# Xác minh — 2026-11-09

## Pipeline

**10 tests mới đạt**: topology21/36 và setup6+6; capture bằng bao vây; blocker cùng màu không bị coi là bao vây bởi đối phương; hai victim là hai action riêng và chỉ một quân bị loại; thắng khi còn2 ở cả hai màu; action trái luật bị từ chối; lặp5 lần vẫn chưa tự hòa; snapshot giữ history/counter; X/H/candidates và gradient/permutation; teacher/budget; supervised2 epoch, checkpoint tag/transactional load; SAC Q và actor thật sau warmup, replay/resume; same-player transitions; không thêm ván cắt ngắn vào replay; ESP và report/resume.

ESP test ghép4 cộng tác viên,6 ván/cá thể →12 physical games và top2. Để kiểm tra trong ngân sách nhỏ, rollout được thay bằng thế terminal-in-one với nước hợp lệ chỉ định. Đây không phải tournament chơi thật từ bàn đầu và không chứng minh sức cờ.

**132 tests hiện có đạt**: lõi4, Chess40, Xiangqi14, Go18, Checker16, Agon14, Shogi17, Data9. Tổng **142 tests đạt**. Sau khi bổ sung21 feature one-hot victim để bảo đảm phân biệt action cùng nguồn/đích,10 tests Watermelon và CLI/notebook được chạy lại. Chỉ mở rộng lựa chọn game của Data.train; không thay luật/mạng lõi các môn khác.

Biểu diễn cuối: X[21,14], initial H[21,33],5 opening candidates với A[5,30]. Snapshot rules version và checkpoint feature names chặn tải lẫn môn/biểu diễn. Action encoded chứa victim, không gộp các lựa chọn bắt quân có cùng endpoint.

## Kiểm chứng bằng Ludii

Ludii JAR1.3.14 SHA256: `248a8bde801f347bc380a4957fdb48012b4bdf234a5591c9bf7479913d73068e`.

Game Watermelon không có trong resources đã kiểm tra. Oracle dùng mô hình `.lud` **do dự án tạo**, bảng21 cell trải thành hàng để giữ ID, các guard trước nước đi biểu diễn graph/capture và remove một victim. Không phải file luật do Ludii phát hành; cùng topology với Python, không là oracle hình học độc lập.

Đã thực thi6 trajectory ngẫu nhiên, tối đa400 ply, seed1729: **2.400 vị trí,14 captures, không có sai khác** về trạng thái, lượt và tập action.0 ván ngẫu nhiên kết thúc trong ngân sách đó; không ghi chúng thành hòa. Đối chiếu thêm **3 fixture kết thúc**, gồm thắng do capture và hai lựa chọn victim khác nhau trong cùng thế, khớp terminal/winner. Những fixture này bổ sung phần mà các trajectory ngẫu nhiên chưa đi tới.

## CLI/notebook và dữ liệu

Đã chạy thật prepare → report_pipeline2 epoch → self_play --train → self_play --resume, trên6 snapshot synthetic được ghi rõ provenance. CLI từ bàn đầu giới hạn2 ply: truncated, không có result,0 SAC updates và0 completed training games; checkpoint/replay rỗng vẫn lưu/khôi phục được. Cập nhật SAC có terminal thật được kiểm tra riêng trong tests. Không gọi fixture synthetic là corpus puzzle/human.

Notebook mới đã kiểm tra schema nbformat và thực thi cả3 code cells mặc định; tạo preview SVG, tensor shapes và một label teacher. Không chạy training dài, không sửa hoặc chạy lại notebook tham khảo gốc. Các file Python được kiểm tra cú pháp.

Tìm kiếm tiếng Anh/Trung phát hiện luật, app và source implementation nhưng chưa tìm được puzzle solution/human game corpus có thể tải và xác định nguồn. Data/WatermelonChess ghi trạng thái0 byte và loader chờ nguồn, không tải padding hay đổi nhãn AI games thành người. Do chưa có dữ liệu thật, chưa có đánh giá supervised trên corpus thực hoặc benchmark sức chơi.

Log, dataset/checkpoint smoke, preview và báo cáo Ludii nằm tại `/LOCAL_HOME/Downloads/AI-Work/outputs/watermelon-validation/`. Dùng lại venv hiện có; Java home/temp tại `AI-Work/work/watermelon-java`. Không cài package hoặc Java toàn cục.
