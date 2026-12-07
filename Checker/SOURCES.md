# Nguồn luật và quyết định triển khai

Đối chiếu ngày 09/11/2026. `../Checker.ipynb` nạp `English Draughts.lud`, không phải International, Russian, Brazilian hoặc Pool Checkers. Các ý tưởng node theo ô, quân thường/vua, đường chéo, quân bị nhảy qua và vùng phong cấp chỉ là tham khảo biểu diễn.

| Nguồn | Cách sử dụng |
| --- | --- |
| [World Checkers/Draughts Federation — Rules of Checkers](https://wcdf.net/rules/rules_of_checkers_english.pdf) | Nguồn luật chính: §§1.15–1.21 về di chuyển/bắt/phong vua; §1.30 về thắng; §1.32 về hòa. |
| [North Carolina Checkers Association — WCDF English Rules](https://nccheckers.org/NCCA/WCDF%20Checker%20-%20Draughts%20-%20English%20Rules.htm) | Đối chiếu bản WCDF được hiệp hội đăng, có nhãn 2025. Đây là bản trình bày lại cùng luật, không coi là bộ luật độc lập thứ hai. |
| [Ludoteka — Checkers Rules](https://www.ludoteka.com/games/checkers/rules) | Nguồn của nền tảng chơi độc lập, xác nhận luật cơ bản, lặp thế và 80 lượt vua không bắt. |
| [Ludii — English Draughts](https://ludii.games/details.php?keyword=English%20Draughts) | Mô tả game và đối chiếu implementation thực tế; đọc resource `lud/board/war/leaping/diagonal/English Draughts.lud` trong JAR đã có. |
| [PDN 3.0 — GameType](https://wiegerw.github.io/pdn/gametype.html), [grammar](https://wiegerw.github.io/pdn/grammar.html) và [examples](https://wiegerw.github.io/pdn/examples.html) | Định nghĩa GameType 21, numeric orientation N1 và cách ghi chuỗi bắt. Importer chỉ hỗ trợ tập con đã ghi trong README. |

## Bộ luật di chuyển

Bàn 8×8, 32 ô tối, mỗi bên 12 quân; P1 Đỏ đi trước. Quân thường đi/bắt chéo về trước, vua đi/bắt chéo hai chiều nhưng không bay. Bắt là bắt buộc, được chọn nhánh không cần tối đa quân. Chuỗi bắt phải hoàn tất; quân bị nhảy chỉ một lần. Phong vua kết thúc lượt ngay. Không còn nước đi là thua, kể cả hết quân.

Một hành động của pipeline là **toàn bộ lượt**, không là từng lần nhảy. Quân bị bắt được giữ làm blocker khi sinh chuỗi, rồi gỡ cùng lúc khi áp dụng lượt hoàn tất. Đường bắt khác nhau vẫn là ứng viên riêng kể cả khi trùng đầu/cuối hoặc cùng tập quân bị bắt; giữ thứ tự từng ô trong action features. Không thêm luật bắt ngược của man, flying kings hoặc bắt tối đa từ hệ khác.

## Giao thức hòa nghiên cứu

Rule ID: `english-draughts-full-turn-auto3-80-v1`. Lưu placement+bên đi sau mỗi lượt hoàn chỉnh. Pipeline tự kết thúc tại **lần xuất hiện thứ ba thực tế** và sau **80 lượt luân phiên không có nước quân thường hoặc bắt quân**. Đồng hồ reset sau bất kỳ nước man nào, không chỉ phong vua, và sau mọi capture; một chuỗi nhảy tính một lượt.

WCDF mô tả quyền trình trọng tài cả thế lặp dự kiến ở nước kế tiếp. Pipeline không có action claim/offer/resign, nên tự phân xử ở thế lặp đã xảy ra; đây là điều chỉnh có chủ ý cho self-play, không khẳng định tái hiện nguyên quy trình trọng tài. Không tự hòa vì một-vua-đối-một-vua hay vì model đánh giá cân bằng. Win vì đối thủ hết nước ưu tiên trước điều kiện hòa tự động.

Không đồng nhất max_plies với đồng hồ hòa: max_plies là cutoff vận hành. Ván bị cắt không có nhãn thắng/hòa/thua và không vào replay. Touch-move, đồng hồ thi đấu và quy trình bốc thăm opening nằm ngoài action space. Opening có seed trong ESP là giao thức đánh giá, không tự nhận thuộc bộ three-move ballots thi đấu.

## Đối chiếu independent engine

Ludii trong notebook chọn từng hop cho một số chuỗi và có thể giữ nguyên mover. Oracle ghép toàn bộ các quyết định liên tiếp của cùng người chơi thành full paths trước khi so sánh. Không chỉ so from/to hoặc số nước. Tại các ranh giới này, so toàn bộ tập chuỗi hợp lệ, placement, phong vua, bên đi và kết quả thắng.

Resource Ludii chỉ có BlockWin, không mã hóa đầy đủ giao thức hòa 3/80 ở trên. Vì vậy oracle tách riêng các ván kết thúc hòa từ protocol Python; không tuyên bố Ludii xác nhận luật hòa. Đã khớp trên 495 trạng thái/8 ván, 149 quân bị bắt, 22 lượt nhiều nhảy và 20 lần phong vua. Có 7 kết quả thắng và 1 ván hòa tự động của pipeline.
