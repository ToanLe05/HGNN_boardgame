# Polygames và transfer giữa game Ludii

Tham chiếu Appendix E của Towards a General Transfer Approach for Policy-Value Networks. Nguồn mô hình khóa ở `eb5390e57cc38e5287bf6dcfb420308a5995d194`, script chuyển mô hình ở `62f0705d119904172d5e5dcf801072f61edca7f8`. Tác giả dùng Ludii 1.1.6 cho transfer. [Polygames](https://github.com/facebookarchive/Polygames) · [Repo thí nghiệm](https://github.com/DennisSoemers/Transfer-DNNs-Ludii-Polygames) · [Kho bản phát hành Ludii](https://ludii.games/download.php)

## Runtime

Notebook điều phối gọi `prepare` để lấy code cùng JAR gốc. Có thể đưa đường dẫn JAR đã tải vào LUDII_1_1_6. Từ một môi trường Linux có Python/PyTorch tương thích, CMake, compiler C++ và JDK, gọi `build(repo, python=..., jobs=...)`. Các tùy chọn build cụ thể phụ thuộc bản PyTorch/CUDA của máy. `preflight` kiểm tra import C++/JNI và thiết bị trước khi mở run. Nếu chỉ cần kiểm tra Java, chạy tác vụ `polygames_prepare` trong notebook. Có thể truyền `compiler_jar` cho Eclipse ECJ khi chỉ có Java runtime. [Tài liệu cài đặt Polygames](https://github.com/facebookarchive/Polygames#installation)

## Protocol

1. Train độc lập trên game nguồn và game đích. Mặc định 20 giờ mỗi tác vụ, một server và bảy client trên tám GPU, 400 rollout MCTS mỗi lượt. Mạng dùng BN, hai kênh ẩn trên mỗi kênh trạng thái, 10 khối residual với 6 lớp mỗi khối.
2. Dùng hai hàm `stateTensorSourceChannels` và `moveTensorSourceChannels` của Ludii để đổi trọng số theo ngữ nghĩa. Cờ zero-shot khiến các tham số mới có giá trị 0. Mô hình fine-tune khởi tạo mới phần tương ứng với kênh chưa có ánh xạ.
3. So sánh zero-shot và fine-tuning với scratch đích bằng MCTS gốc. Mặc định 300 ván với 800 rollout mỗi bên mỗi lượt. Tùy chọn tạo thêm scratch đích 40 giờ làm đối chứng.
4. `Budget` cho phép điều chỉnh tài nguyên. Phụ lục giảm `max_batch` xuống 400 cho Breakthrough, Hasami Shogi, Kyoto Shogi, Minishogi, Shogi và Tobi Shogi. Dùng budget thu gọn để kiểm tra entry point.

Lưu cấu hình game và variant đầy đủ trong từng run. Output gồm checkpoint cục bộ, ánh xạ kênh, log từng tiến trình và log đánh giá. Các script gốc ghi nhánh/revision khi chạy nhưng repo thí nghiệm chưa khóa chính xác checkout Polygames lịch sử. Checkout archive được ghi trong manifest của run. Cặp ví dụ trong notebook là Hex 9×9 và 13×13. Danh sách cặp của một lần chạy do người chạy chọn.
