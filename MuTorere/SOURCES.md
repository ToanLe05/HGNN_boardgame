# Nguồn — 2026-11-09

1. [Ludii portal Mu Torere](https://ludii.games/details.php?keyword=Mu%20Torere) và game `/lud/board/space/blocking/Mu Torere.lud` trong JAR1.3.14. Nguồn ưu tiên cho các option, numbering, setup và chuyển trạng thái. Chọn Wheel / Adjacent Enemy to Centre, không mặc định lấy FirstMove chỉ vì portal đang hiển thị ruleset đó. File game trích trong package giữ metadata Eric Piette, Best/Murray/Jellis và rulesets gốc.
2. Cameron Browne, [Which Rules for Mu Torere?](https://ludeme.eu/outputs/mu-torere-2.pdf): phân tích5 nhóm luật khác nhau, đặc biệt phân biệt yêu cầu kề địch cho mọi nước với chỉ khi vào tâm. Không nhận các profile này là tương đương. Truy cập toàn văn web bị timeout trong lượt này; dùng phần indexed text cùng source game cụ thể để đối chiếu.
3. [Board and Pieces — Mu Torere](https://sites.google.com/site/boardandpieces/list-of-games/mu-torere): graph vành8 + tâm, mục tiêu phong tỏa và khác biệt biến thể.
4. [Cambridge NRICH — Mū Tōrere](https://nrich.maths.org/games/mu-torere): đối chiếu board/quân/cách phong tỏa. Trang mô tả điều kiện kề địch rộng hơn; không dùng để thay đổi profile E đã chọn.
5. [AiAi report — Stephen Tavener](https://mrraow.com/uploads/AiAiReports/Mu%20Torere/Mu%20Torere.html): indexed report30/03/2022,1.000 ván máy,9 puzzle dạng hình/lời giải; first move có thể không duy nhất. Không phải human corpus. Các lần tải trực tiếp trong lượt này không thành công, lỗi được ghi trong Data/MuTorere; không suy ra license hoặc byte dữ liệu đã tải từ việc kết quả search có tồn tại.
6. [BioGlow implementation](https://bioglow.itch.io/mu-torere), [Dagaz](https://dagazproject.github.io/): có game chơi được; không tìm được dữ liệu trận người có thể tải để gắn nhãn corpus từ các trang đó. Khả năng multiplayer không tự chứng minh có kho trận đấu công khai.

Notebook `Mu Torere.ipynb` tham khảo cách lấy state/actions từ Ludii; pipeline mới cố định ruleset, dùng graph/tensors và scorer chung của Chess. Không dùng code notebook làm nguồn luật duy nhất, không chạy lại self-play hoặc đổi dữ liệu cũ.

Oracle kiểm tra board adjacency của Ludii độc lập với hằng số topology Python, rồi kiểm tra hết các trạng thái/transitions có thể tới. Tablebase tự sinh là một tầng phân tích khác, không phải dữ liệu người hay dữ liệu puzzle tải về.

Hai ảnh chiến thuật đầu của Board and Pieces đã tải/xem trực tiếp; giữ nhãn vành1–8, tâm0. Bản chép có4 task/5 policy targets: phương án phòng thủ suy ra từ đối chiếu hai lựa chọn, bài trừng phạt theo chuỗi trang nêu; tất cả được tablebase kiểm tra. Không dùng sơ đồ thứ3 khác biến thể. Có ghi nguồn, hash và transformation; không gọi là trận người.
