# Agon, tương ứng notebook `Agon.ipynb`

Đối chiếu ngày 09/11/2026. Notebook `../Agon.ipynb` ghi rõ AGON và nạp `/lud/board/race/fill/Agon.lud`. Package `Agon/` triển khai **Agon (Queen's Guard)**; metadata trò chơi dùng `agon`.

| Nguồn đã đọc | Vai trò và khác biệt |
| --- | --- |
| [Ludii / Digital Ludeme Project — Agon](https://ludii.games/details.php?keyword=Agon) | Mô tả bộ luật thực thi được chọn, bố trí cố định, trả quân, thắng và thua vì chặn ngai. |
| [A4 Games — Agon, bản trình bày dẫn R. C. Bell](https://a4gamescompany.wordpress.com/agon-the-queens-guards/) | Đối chiếu luật di chuyển, trả hậu trước, không tự đi vào kẹp và thua khi sáu lính vây ngai trống. |
| [BEAD — Agon](https://www.bead.game/games/traditional/agon) | Nguồn trình bày của nhà phát hành để đối chiếu; có mâu thuẫn giữa số quân ở phần setup và mục tiêu, và gọi trường hợp chặn ngai là hòa. Không dùng các điểm mâu thuẫn đó làm luật pipeline. |
| `LudiiPythonAI/Ludii.jar`, resource `lud/board/race/fill/Agon.lud` và `InterveneCapture.def` | Đọc mã luật cục bộ, metadata version 1.3.14; kiểm tra cách lưu state flag và nhánh priority trả quân. Không dùng output notebook làm bằng chứng duy nhất. |

## Bộ luật được khóa

Bàn 91 ô, mỗi bên một hậu và sáu lính, theo bố trí cố định của Ludii. Đi thường một ô lục giác, ngang vòng hoặc vào trong, tới ô trống; chỉ hậu vào ngai. Không được đi thường vào giữa hai quân đối phương trên đường thẳng. Kẹp quân đánh dấu quân bị bắt; quân vẫn chiếm ô cho đến lượt chủ quân trả nó về vị trí khác. Trả hậu được ưu tiên, tới một ô trống bất kỳ; trả lính tới một ô trống vòng ngoài. Mỗi lượt trả một quân, hai bên vẫn luân phiên.

Sáu lính quanh ngai cùng hậu của mình ở giữa là thắng; nếu sáu lính quanh ngai nhưng hậu mình không ở giữa thì thua. Không dùng biến thể BEAD gọi trường hợp đó là hòa. Không dùng biến thể chỉ lùi một vòng hoặc biến thể đối phương chọn nơi trả hậu.

## Chi tiết formal và giới hạn

Rule ID `agon-ludii-1.3.14-fixed-v1` chọn đúng nhánh formal của Ludii đã đọc: trả quân chỉ di chuyển và xóa flag, không chạy custodial capture hoặc kiểm tra kẹp của nước đi thường. Vì thế một hậu đang bị bắt có thể được trả vào ô vốn nằm giữa quân địch; không tự tái đánh dấu nó ngay. Đây là quyết định đặc tả minh bạch, không khẳng định mọi cách diễn giải luật Bell đều giống nhau.

Cờ bị bắt tồn tại tới khi trả quân, kể cả hình kẹp đã thay đổi. Chỉ nhìn các piece IDs/owner là thiếu thông tin luật. Không thêm cầu hòa hoặc luật lặp ba lần. Trường hợp không có nước hợp lệ dùng convention hòa được ghi riêng; không ép biến ván bị cắt bởi budget thành hòa. Các trường hợp hết nước chưa xuất hiện trong đối chiếu ngẫu nhiên; không tuyên bố xử lý tương đương mọi cơ chế pass mặc định của Ludii ở trạng thái giả lập bất thường.

Notebook gốc có repeat_bias/repeat auxiliary loss và ngắt khi lặp nhiều lần; pipeline không coi các heuristic ấy là luật hay ground-truth kết quả. `max_plies` chỉ truncation, không kết quả ván và không được vào replay. Không mô phỏng touch-move, đồng hồ, gieo xúc xắc chọn bên bắt đầu hoặc giai đoạn đặt quân tùy chọn.

## Truy vết đối chiếu

Đã chạy cả hai bộ thực thi trên 8 ván, seed 1729, tối đa 300 quyết định/ván: 1.774 trạng thái được so sánh, gồm pieces, captured flags, bên đến lượt khi chưa kết thúc, toàn bộ tập nước hợp lệ và kết quả. Có 73 lần đánh dấu bắt, 72 lượt trả quân và 5 ván kết thúc; 3 ván hết budget không gọi là hòa. Ludii giữ mover cuối ở trạng thái terminal, nên chỉ so winner/ranking thay vì ép mover terminal giống state sau đổi lượt của Python.

SHA-256 của JAR đã dùng: `248a8bde801f347bc380a4957fdb48012b4bdf234a5591c9bf7479913d73068e`. Đây là kiểm chứng thực nghiệm đáng kể, không chứng minh tương đương trên mọi trạng thái có thể có. Oracle là dependency tùy chọn, không phải thành phần môi trường train/inference.
