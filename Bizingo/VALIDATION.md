# Xác minh Bizingo — 2026-11-12

## Luật và dữ liệu

- Bàn compiled chính thức Ludii1.3.14:157 ô, phase0/1 là82/75,16 soldiers +2 captains mỗi bên,34 nước mở đầu. Topology, resource và JAR checksum giữ trong package. Resource portal trùng byte resource JAR.
- Oracle ngẫu nhiên4 ván×500 ply:2.000 vị trí có kiểm toàn tập nước hợp lệ, vị trí/loại quân và lượt;18 enemy captures,11 suicides; không ván nào kết thúc trong budget này. Không gán hòa cho các ván bị cắt.
-9 fixture chiến thuật đối chiếu chính play/end clauses Ludii (chỉ thay setup, đặt mover context khi P2): bắt lính, thủ lĩnh miễn bắt bởi3 lính, bắt thủ lĩnh có captain, biên cần captain, biên phase1 vây3, suicide, ưu tiên bắt địch và bắt2 quân đồng thời. Tất cả khớp trạng thái và kết quả terminal. Topology chung với oracle nên không tuyên bố hai mô hình hình học độc lập.
-2 trial raw từ Ludii1.3.0,663.133 byte,5.000 decision plies đều replay được. Kiểm36 setup placements, từng from/to/mover, legal-count, remove consequences và termination. Parser từ chối unknown effects hoặc capture khác. SHA/path/URL/credit/license giữ trong manifest. Hai URL commit-pinned đã tải kiểm byte riêng.
-3 segments24 rows:16 train,8 validation; bỏ nguyên1 opening segment trùng chéo split. Fallback8 công bố rõ, giữ2492 prefix moves cho ending. Chưa có human/puzzle corpus tìm được; không có test độc lập. Random trial TurnLimit chỉ policy, không có value labels.

## Pipeline

14 test riêng đạt: topology/setup/mobility, capture/captain/edge/suicide/priority/multiple captures, roundtrip/illegal states, tensor/backward/candidate permutation, toàn trial replay và corruption rejection, split/value labels, supervised/transactional checkpoint, common Data.train với test vắng, search budget, SAC actor/full resume, truncation/replay và ESP budget rejection.

Notebook4 code cells đã chạy thành công: public-data supervised2 epoch, generated tactical terminal fixture SAC4 critic/2 actor updates với warmup2, save actor/SAC/replay và teacher policy label. Đây là fixture smoke, không phải ván agent hoàn tất từ setup chuẩn. RUN_ESP mặc địnhFalse.

Report từ setup chuẩn đã chạy supervised2 epoch và self-play200 ply: ván truncated,0 completed,0 SAC updates; replay rỗng đúng protocol, không hòa giả. Chưa tuyên bố agent học được chơi tốt hoặc hoàn tất giải ESP. Test ESP cố ý budget1 để xác nhận generation bị từ chối và không ghi archive. Đã kiểm schema và điều kiện cân bằng lịch qua lõi sẵn có.

Corpus teacher sinh riêng24 rows có3 tập đã train1 epoch và evaluate test; không trộn vào Data/Bizingo hoặc gọi là public/human data. Heuristic chỉ chọn policy, value chỉ khi bounded terminal result được chứng minh. Không coi metric trên mẫu nhỏ này là benchmark.

Actor/SAC checkpoint giữ checksum resource/topology, game và feature schema; không tương thích Chess. Cải tiến normalization/mask/SAC budget/mutation diagnostics hiện có được dùng lại. Data.train thêm Bizingo và cơ chế loader khai báo REQUIRED_SPLITS; loader khác vẫn mặc định đủ train/validation/test. Test vắng được ghi null.

## Lưu trữ

Không cài mới package hoặc Java toàn cục. Dùng `AI-Work/work/xiangqi-venv`. JVM home/tmp và fixture `.lud` ở `AI-Work/work/bizingo-java`; test/scratch dưới `AI-Work/work`. Notebook model ở `AI-Work/outputs/bizingo-notebook`; log/model/report/teacher smoke và regression ở `AI-Work/outputs/bizingo-validation`. Source/game/raw records ở repo được người dùng chỉ định. Cache app quản lý không di chuyển.

Hồi quy cuối:230 test lõi/Data/13 adapter trước đều đạt, cộng14 test Bizingo =244 test đạt. Notebook được chạy lại với metadata nguồn cuối; hash dataset trong report khớp rows.jsonl hiện tại.
