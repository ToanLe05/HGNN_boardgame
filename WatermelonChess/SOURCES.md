# Nguồn — đối chiếu 2026-11-09

- [Board and Pieces — Watermelon Chess](https://sites.google.com/site/boardandpieces/list-of-games/watermelon-chess):21 điểm,6 quân, bước đến điểm kề trống, bao vây hoàn toàn bằng quân đối phương, tối đa một quân bắt mỗi lượt, thắng khi còn2. Đây là nguồn ưu tiên cho capture profile đã chọn.
- [What Do We Do All Day — Watermelon Chess](https://www.whatdowedoallday.com/watermelon-chess/): đối chiếu setup/di chuyển/bắt và ngưỡng2; trao đổi cuối trang cũng cho thấy không thống nhất về bắt nhóm. Không suy quy tắc Go từ từ “surround”.
- [Walnut School worksheet](https://walnut.school/wp-content/uploads/2023/03/ABEC05SAT1302-Watermelon-Chess-Std-5.pdf): tài liệu dạy chơi và ngưỡng kết thúc2 quân.
- [Folkboardgames — Six Seated Pieces](https://folkboardgames.com/rules/watermelon-chess-six-seated-pieces/): kết quả tìm kiếm mô tả biến thể bắt cả nhóm; trang đầy đủ trả403 lúc truy cập. Chỉ ghi nhận để nhận diện khác biệt, không dùng làm nguồn luật chuẩn của pipeline.
- [Ludii](https://ludii.games/), [source tree](https://github.com/Ludeme/Ludii), [language reference](https://ludii.games/downloads/LudiiLanguageReference.pdf): ưu tiên kiểm tra JAR trong workspace và danh mục nguồn. JAR1.3.14 không chứa tên/alias Watermelon khi kiểm tra `.lud` resources; source tree được tìm tên game. Không có bằng chứng đủ để gọi biến thể đang triển khai là built-in Ludii. Project-authored `.lud` dùng language/engine Ludii và được thực thi để đối chiếu; không phải dữ liệu trận đấu hoặc bản luật do Ludii phát hành.
- [wsp50317/Watermelon-Chess-With-AI](https://github.com/wsp50317/Watermelon-Chess-With-AI): source/assets game AI, đã kiểm tra tree, không phát hiện corpus puzzle/human match để lấy làm dữ liệu huấn luyện.
- [Dagaz](https://dagazproject.github.io/): có implementation chơi được; không coi implementation là corpus ván người.

Notebook gốc dùng adjacency21 nút, action có victim, HGNN roles và một số lựa chọn chống vòng lặp. Pipeline tham khảo graph/ID nhưng thay mạng bằng lõi chung của Chess; legality theo profile được ghi ở README, không sao chép phần reward/repetition shaping thành luật.

Mô hình Ludii dùng cùng graph ID và setup; vì vậy kết quả oracle chỉ kiểm chứng biểu thức capture, tập action, trạng thái và terminal trên mô hình do dự án tạo. Nó không kiểm chứng độc lập rằng graph hoặc lựa chọn biến thể là duy nhất đúng trong truyền thống dân gian. Giới hạn này là một phần của kết quả, không bị che bằng nhãn “official Ludii”.
