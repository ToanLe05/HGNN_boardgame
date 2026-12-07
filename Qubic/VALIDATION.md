# Xác minh Qubic — 2026-11-13

Môi trường CPU: `/LOCAL_HOME/Downloads/AI-Work/work/xiangqi-venv/bin/python`, Python3.12/PyTorch2.15.0. Dùng lại dependency hiện có; không cài global. Logs/checkpoint tạm/Java home và runtime đều ở AI-Work. Notebook tham khảo gốc và các luật của game khác không sửa.

## Luật và dữ liệu

- Native kiểm76 đường standard (48 trục/24 chéo phẳng/4 chéo không gian) và56 đường Ludii. Mỗi đường có witness ván thắng đúng nước thứ7; kiểm đặt quân trên tầng cao khi dưới trống, chặn chơi sau terminal, đếm quân/lượt, snapshot và ván hòa64 nước.
- Oracle độc lập dùng **file game chính thức trong Ludii1.3.14**, chọn option4×4×4 rõ ràng:50/50 ván hoàn tất,1.887 vị trí khớp về quân/lượt/legal moves/outcome; toàn bộ56 đường thắng khớp; ván hòa bàn đầy khớp với2 forced-pass được gộp. Kết quả: `AI-Work/outputs/qubic-validation/ludii-oracle.json`. Không dùng oracle này để tuyên bố standard76 tương đương Ludii56.
- Dictionary gốc:2.929/2.929 entry parse hợp lệ,0 entry bị loại; target giữ nguyên tọa độ xuất bản, hợp lệ và không terminal. SHA256 được kiểm khi load; giữ credit/điều kiện sử dụng.
- Canonical group192 automorphism standard76; verify mọi permutation bảo toàn toàn bộ winning-line set. Với Ludii56 cũng kiểm768 permutation của nhóm planar×layer. Corpus2.929 canonical group riêng:2050 train/439 validation/440 test; không rò đối xứng giữa split, policy-only. Các split cùng một dictionary, không phải ván/book độc lập.
- Từ chối đưa corpus standard76 vào run ludii56; teacher cho Ludii được sinh riêng vào output và ghi `generated_teacher`.

## Pipeline

- **284 test đạt** qua19 nhóm discovery:259 test cũ của lõi/dữ liệu/15 adapter,13 test Qubic và12 test Experiments. Kết quả từng nhóm/log: `AI-Work/outputs/qubic-validation/regression/results.json` và các `.log` cạnh đó.
- Kiểm native supervised/backprop, checkpoint load giao dịch và từ chối sai game; bounded teacher có forced-win/budget; self-play cùng người/reward/draw/truncation; SAC có actor update thật và lưu/phục hồi critic/optimizer/replay; native modular ESP qua1 generation và không commit khi fitness bị cắt.
- Runner toàn phần có1 epoch supervised,1 generation elite GA, self-play/SAC cập nhật actor/critic, crossover/mutation,4 elite archive đã đánh giá (2 elite ×2 thế hệ), test cân bằng bên với baseline và xuất HTML/PNG/SVG.
- Notebook `Qubic/pipeline.ipynb` chạy bằng **kernel thật qua nbclient**, cả standard76 và ludii56 đều `completed`. Mỗi run có2 actor update tổng từ2 learner,4 hàng baseline test, không trận cắt; checkpoint cuối đọc lại được. Bản có output và đường dẫn report nằm trong `AI-Work/outputs/qubic-validation/notebook-checks.json` và `Qubic-*.executed.ipynb`.
- Notebook chung chạy Qubic làm nguồn và Toono làm đích với4 nhánh same-game/zero-shot/fine-tune/scratch. Zero-shot giữ nguyên hash; fine-tune đổi hash và có optimizer update; các nhánh đích dùng cùng hash dữ liệu. Kết quả: `suite-notebook-checks.json`, `All_Games-Qubic.executed.ipynb` trong thư mục validation.
- Schema chung16 môn nhận cả16 encoder trên cùng model. Checkpoint actor schema15 môn được mở rộng bằng cột mới có trọng số0 sau khi kiểm fingerprint; kiểm logits/value cũ khớp và từ chối fingerprint sai. Đã nạp thử checkpoint Toono thật từ thí nghiệm trước để forward64 nước Qubic hợp lệ.
- Đã xem hình train/test và diagnostics của hai run. Hình không có value error khi corpus thiếu value label; không gán N/A thành kết quả đo.

Đây là kiểm chứng luồng thực thi bằng ngân sách smoke trên CPU, không phải huấn luyện lớn hoặc chứng minh sức cờ/transfer. GPU và thí nghiệm nhiều seed/ngân sách dài chưa được chạy. Các mẫu dictionary không xác lập một benchmark human-vs-human hoặc puzzle solution mới.
