# Nguồn Mini Hexchess — 2026-11-10

- [Chess Variants: Mini Hexchess](https://www.chessvariants.com/hexagonal.dir/minihex.html): nguồn tác giả; trang trả403 khi thử truy cập trong lượt này, không giả nhận đã đọc đầy đủ.
- [Green Chess rules](https://greenchess.net/rules.php?v=mini-hex): xác nhận no queen/castling/double-step, phong R/B/N và bàn37 ô. [Danh sách ván](https://greenchess.net/games.php?v=mini-hex) là nguồn corpus thực. Các trang game và POST positions là public read-only; không có thao tác gửi tin/chat hoặc đổi trạng thái game.
- [Fairy-Stockfish official variant configuration](https://github.com/fairy-stockfish/Fairy-Stockfish/wiki/Variant-configuration): cấu hình Mini HexChess isomorphic với ChessVariants, Betza/mobility/promotion masks. Bản cố định trong variants.ini; runtime pin pyffish0.0.90. Không lấy luật của các game trùng tên minihex (Hex, hex editor, RPG).
- Ludii1.3.14 resource `/lud/board/war/replacement/checkmate/chess/Mini Hexchess.lud`, giữ nguyên trong package. Movement độc lập được so với pyffish; promotion2 bước Ludii được gộp thành1 move để so. Counter/draw protocol khác nên không tuyên bố đồng nhất mọi termination. Bản mô tả trong resource có lỗi cạnh5/37 ô; compiled board thật là37.

Source game có tên/status tài khoản công khai. Không thấy license corpus riêng được xác minh; giấy phép ảnh CC BY-SA trên trang downloads không suy ra giấy phép game records. Giữ URL/hash/request parameters. Không thực thi JavaScript tải xuống. Chưa tìm được puzzle kèm solution đúng biến thể để tải; fallback8 ply được công bố riêng.

`nMoveRuleTypes = p` được đặt rõ để custom pawn reset counter; default pawn set trước khi cấu hình custom piece không đủ. Đã thêm test reset sau c3d4.
