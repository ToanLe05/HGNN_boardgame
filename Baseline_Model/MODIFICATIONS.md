# Báo cáo điều chỉnh baseline

## Bổ sung hai game gốc Chess/Xiangqi — 18/11/2026

Yêu cầu bắt buộc hai game đã có trong dự án dùng đúng registry 16 game của Experiments.config. Othello thêm ở lượt trước và PGX Go khác luật không được tính là hai lựa chọn mới. Tải Sunfish NNUE bản public net128kb8 (7.520.548 byte) và Fairy-Stockfish 14 default HCE cho Xiangqi (927.176 byte binary Mac). Hai instance thuộc PublicCheckpoint/Engine sẵn có, không tự thêm hai descriptor paper mới vào bảng 52.

1. **Không sửa upstream:** pin commit, hash tất cả file tracked hiện diện; Sunfish net128kb8 mặc định đã qua kiểm đấu được native verify trên 1.558 thế (native_verify_play_confirmed.log). File net128 537KiB nhỏ hơn được lịch sử tác giả gọi là test net, nên các lượt dò ban đầu dùng nó không tính vào kết quả chính; đã chuyển sang checkpoint mặc định nguyên trạng 7.520.548 byte trước bộ đánh giá. Không tự chuyển đổi/prune/quantize. Fairy dùng HCE mặc định native, không phải neural checkpoint.
2. **Build Fairy trên M1:** source v14 có `-fexperimental-new-pass-manager` bị Clang 16 bỏ; link LTO sau đó lỗi IO bad file descriptor. Shim `runtime/clang14_compat.py` ngoài source bỏ flag cũ và `-flto`, giữ các flag còn lại (O3, ARM64, LARGEBOARDS, defines). Không sửa C++, search hoặc evaluator. `build.log`, `build_compatible.log`, `build_no_lto.log` giữ lịch sử. Bỏ LTO có thể ảnh hưởng tốc độ; không coi throughput là native release benchmark. Build đầu dùng TMPDIR hệ thống; build sau đặt runtime/tmp. Không khẳng định mọi cache hệ thống đã được chuyển.
3. **Cầu nối UCI:** native_engine_bridge chỉ gửi root/history, đặt Threads=1/Hash=16/Ponder=false nếu native có option và giới hạn node. Không đưa root_moves, mask hoặc fallback vào search. Nước trả về sai luật giữ là lỗi/forfeit. Cache/TT reset qua ucinewgame mỗi ván; thêm begin_match cho đối thủ object trong common evaluator, không đổi hành vi đối thủ random/greedy cũ.
4. **Luật:** Chess dùng python-chess + project khóa claim_draw; Xiangqi dùng nguyên Board pyffish 0.0.90. Kiểm FEN và toàn bộ legal set ở 30 thế liên tiếp; dùng tọa độ a1..i10, không kiểu Pikafish a0..i9. Native search có thể khác cách xét hòa/lặp so với authoritative terminal của project; không sửa engine cho giống. Không tuyên bố proof tương thích mọi thế.
5. **So sánh HGNN:** nạp elite_01 của đợt Chess native đã có, chọn trước test mới; dùng loader/policy gốc, temperature0, không chỉnh trọng số. Thi đấu cùng opening/đổi bên ở node512/2048 của Sunfish; thêm HGNN/random cùng protocol. Đây không phải ngân sách huấn luyện/latency ngang nhau. Không có checkpoint HGNN Xiangqi tương thích để nạp; không chuyển Chess weights sang Xiangqi.
6. **Mode không khả thi:** hai baseline mới frozen đúng thiết kế sheet. Sunfish trainer cần Lichess engine-evaluation corpus/float checkpoint phù hợp, hiện không có; không giả train trên puzzle labels với objective khác. Fairy HCE không có neural train/fine-tune API. CAPABILITIES.json ghi trạng thái chưa thực hiện/không áp dụng, không biến thành pass.
7. **Đo tài nguyên:** báo riêng parent RSS và child engine peak/CPU; tổng hai peak chỉ là upper bound cho process group, không là đỉnh đồng thời đo trực tiếp. Các baseline cũ tiếp tục native train/fine-tune/test; native PGX Go/Othello ghi auxiliary, không nhập kết quả vào Chess/Xiangqi hay bảng xếp hạng trộn game.

## Đợt mở rộng 18/11/2026

Giới hạn 2 giờ cũ đã được người dùng cho phép vượt để mở rộng. Có bốn instance chạy thật thuộc ba họ: KLENT Hex, PGX Hex, PGX Go 9×9 và AlphaZero General Othello 6×6. Không chỉnh file tracked upstream hoặc checkpoint công khai; kiểm SHA256 và git diff trong `resource-report/expanded/resources_and_sources.json`. Các phần bên dưới mục này ghi lịch sử những đợt trước.

- **Othello mới:** thêm `Othello/rules.py` và `environment.py` độc lập, đối chiếu 100 ván đầy đủ với luật tác giả, kể cả forced pass. Đây là môi trường bổ sung trong dự án; chưa nối vào schema HGNN hay runner chung 16 game.
- **Lỗi hòa gốc:** `OthelloGame.getGameEnded` trả -1 cho cả hai bên khi terminal hòa. Giữ nguyên trong native Coach và MCTS. Evaluator dự án chấm hòa đúng 0,5. Vì vậy semantics của search/training và evaluator khác ở thế hòa; không tuyên bố tương thích hoàn toàn hoặc sửa lỗi ngầm.
- **NumPy:** upstream gọi `ndarray.tostring()`, đã bị loại khỏi NumPy hiện tại. Subclass ngoài source chỉ thay key serialization bằng `tobytes()`, vốn là alias tương đương; không đổi thứ tự byte, tensor, hash key, loss hay quy tắc search. Những lần thử thất bại được giữ trong log `.attempt1.log` và `previous_attempts`.
- **AlphaZero General:** dùng nguyên NNetWrapper, Coach và MCTS; không đổi 512 channels, layers, losses, Adam, augmentation hoặc gate chọn model 0,6. Giảm từ lịch dài xuống 1 iteration × 4 episode, 16 simulations/nước, 2 epoch; batch 64 giữ mặc định. Coach có thể loại bản cập nhật; `final.pth.tar` là model được native gate chọn, không mặc định đã thay đổi. Fine-tune từ public weights với optimizer mới đúng hành vi NNetWrapper.train gốc. Test cả greedy policy và MCTS16; MCTS16 là cấu hình giảm compute, không là sức mạnh checkpoint đầy đủ search.
- **PGX Go:** dùng checkpoint và loader PGX 2.5.0 gốc, không đổi kiến trúc hoặc lượng tử hóa. Cầu nối dùng native PGX rules: cấm suicide, PSK vi phạm bị xử thua, giới hạn 162 nước, komi 7,5. `Go/rules.py` hiện có là Tromp–Taylor, khác suicide/PSK/end condition; không đưa native Go vào nhãn tương thích project Go. Báo cáo là track luật PGX riêng.
- **PGX learning track bổ sung:** dùng nguyên các hàm selfplay, compute_loss_input, loss_fn, train của `examples/alphazero/train.py`. Native Gumbel AlphaZero example tự lưu ý khác learning details với AlphaZero gốc. Orchestrator ngoài source tắt wandb/debug evaluation, giới hạn 1 iteration, batch selfplay 2, simulations 4, 128 bước Hex hoặc 162 Go, batch train 4, giữ 6 blocks × 128 channels. Warmstart từ public weights chỉ được phép nếu tree/shape khớp và forward sai khác ≤1e-6; Adam mới. Không coi example này là bằng chứng recipe huấn luyện lịch sử của checkpoint công khai.
- **PGX output:** giữ nguyên arrays params/state; chỉ đóng container pickle theo schema inference native `{args, params, state}` để nạp lại bằng loader gốc. Optimizer lưu riêng. Checkpoint public nguyên vẹn; các bản mới nằm trong từng `runs/.../checkpoints`.
- **Đánh giá:** 3 seed, 12 ván/test, hai bên cùng opening ngẫu nhiên 2 nước. Go/Hex/Othello báo riêng. Othello có đối thủ random và greedy đếm quân một nước, chỉ là đối thủ kiểm tra. Không có bảng xếp hạng trộn ba game, so sánh sample efficiency giữa pretraining không bằng nhau, hoặc chuyển game giả định. Hash, command, raw moves, RSS và thời gian nằm trong suite và từng output.
- **Runtime:** reuse JAX/PyTorch CPU có sẵn; thêm mctx 0.0.5, optax 0.2.4, chex 0.1.87, toolz 1.0.0, etils 1.10.0 vào venv trong project. Dependency/source gốc không sửa. Các phép probe có thể trùng thời gian với job đang chạy; số đo là chi phí thực tế của tiến trình, không benchmark CPU cô lập.

Mã giả của các mục chưa triển khai vẫn là mã giả. Không thay chúng bằng agent random rồi báo đã chạy baseline đó.

## Bổ sung đợt giới hạn 2 giờ

KLENT upstream không sửa. Wrapper CLI thêm đo wall/CPU/RSS vào `resources.json` và chặn ghi đè output có dữ liệu. Evaluator chung sửa main score thành null khi schedule có truncated, vẫn giữ completed_score diagnostic. Không đổi native network/loss/weights/update equations.

PGXCheckpoint dùng official PGX 2.5.0 loader và weights hex_v0 nguyên trạng. Thêm adapter ngoài source dùng project Hex bridge hiện có, greedy legal argmax, CLI download có khóa file, source/checkpoint hashing và đo resources. Không train/fine-tune, không thêm MCTS. Installed native loader đã đối chiếu hash với tag v2.5.0. Source/checkpoint provenance ở `PGXCheckpoint/{SOURCE,CHECKPOINT}.json`.

Hai method dùng Keras/Haiku khác nhau; thời gian đo gồm adapter/framework và load/warmup, không là so sánh tốc độ thuật toán thuần. Checkpoint PGX pretrained và KLENT mới học 256 bước có ngân sách nguồn không tương đương. Không diễn giải thắng 4–6 ván thành ưu thế học hoặc tái lập paper. Các thiết kế hoãn được chuyển thư mục, không thay nội dung thuật toán gốc.

## Phạm vi

Chỉ KLENT được giữ theo yêu cầu thu hẹp. Source tải từ https://github.com/KazukiOhta/klent ; version chính xác và checksum ở `KLENT/SOURCE.json`. Đây là release ICML 2026; không mặc định đồng nhất với code từng dùng ở arXiv v1.

## Không thay đổi

Không chỉnh file tracked trong `KLENT/upstream`, không thay layer, số kênh/block, activation, loss, target, λ-return, optimizer rule, hyperparameter mặc định hoặc thuật toán self-play. Không thay bằng HGNN. Không lượng tử hóa.

## Những điều chỉnh bên ngoài source

1. **CPU trên M1:** dùng JAX/JAXlib 0.4.35 CPU thay `jax[cuda12]`/jaxlib 0.4.34 upstream. Keras 3.7.0, PGX 2.5.0. Sai khác runtime phải được lưu khi so kết quả; file dependency gốc không sửa.
2. **Hex action mapping:** row-major PGX khớp row-major dự án; không transpose. PGX kiểm thắng theo màu của lượt tiếp theo nên cần đọc cùng thứ tự cập nhật state. Swap giữ thành một action riêng; không thay tensor input model. Chỉ Hex 11×11 có swap được hỗ trợ. Kiểm thử full-game đã phát hiện và loại bỏ phép transpose sai trong adapter nháp trước khi huấn luyện.
3. **ProjectHex:** gọi luật Hex của dự án qua `jax.pure_callback`, đối chiếu từng transition với PGX (quân, lượt, legal actions, terminal, winner/reward). Sai lệch dừng run; không âm thầm sửa nước hoặc sửa luật. PGX vẫn cung cấp tensor và state JAX. Có overhead callback; không coi tốc độ này là native throughput.
4. **Nạp chương trình gốc:** AST loader thực thi functions và model init từ file gốc, bỏ auto-call cuối module để có thể nạp checkpoint và thay environment trước `main()`. Không viết lại các function huấn luyện. Can thiệp được giới hạn vào các điểm trong `run.py` và cần xem lại nếu nâng source revision.
5. **Logging/evaluation nội bộ:** tắt wandb; bỏ tải opponent PGX tự động. Metric progress nội bộ dùng uniform logits. Test cuối dùng evaluator dự án đổi bên, mặc định random hoặc HGNN truyền vào. Đây là thay đổi **đối thủ đánh giá nội bộ**, không phải kết quả benchmark tác giả.
6. **Fine-tune:** nạp đúng weights Keras, giữ objective/mạng; optimizer bắt đầu mới. Không tuyên bố resume nguyên optimizer/training trajectory.
7. **Smoke:** chỉ giảm batch/vmap/steps/evaluation count/ngân sách; mọi override ghi `run.json`. Smoke checkpoint là model tự train rất ngắn, không phải paper checkpoint.
8. **Evaluation chung:** dùng greedy logits như upstream evaluate; seed/openings ghép cặp, báo illegal-forfeit và truncation riêng. Không thêm MCTS hoặc chọn theo Q vào KLENT.
9. **Các khác biệt dependency khác:** NumPy thực tế 2.5.4 thay 2.0.2; SciPy 1.18.1 thay 1.14.1. Danh sách package cài riêng ở `KLENT/runtime-lock.txt`; phiên bản quan trọng có trong từng `run.json`. Không coi môi trường CPU này là reproduction bit-for-bit. Nhãn `gpu_hours` trong log gốc vẫn do source tác giả sinh ra, nhưng các run ở đây chạy CPU; không diễn giải thành GPU-hours thực tế.
10. **Seed:** giữ cách seed trong upstream. `config.seed` điều khiển KeyGenerator JAX; upstream không gọi global Keras seed trước tạo mạng. Không khẳng định seed này đảm bảo tái lập toàn bộ khởi tạo mạng bit-for-bit.

## Giới hạn

Chưa có pretrained checkpoint tác giả được xác minh trong release tải. Chưa tuyên bố tái lập sức mạnh bài báo. Chưa tích hợp Go vì cần kiểm tra ko/superko/scoring/pass; không cho phép dùng cờ vua chuẩn thay Gardner Chess hoặc Shogi chuẩn thay Animal Shogi. Những môn này nằm ngoài baseline đang bật.

## Vị trí lưu

Toàn bộ mã mới, dependency, cache và output của bước này ở `Baseline_Model` trong project Downloads. Runtime mượn package có sẵn qua read-only `.pth`; không sửa environment đó. Không có dữ liệu/trọng số C1 còn giữ sau yêu cầu dừng. Không tuyên bố cache của mọi ứng dụng đã được di chuyển.

Một lệnh kiểm chứng checkpoint độc lập đã tạo font cache tạm ở `/tmp/matplotlib-dezqht0i` do thiếu MPLCONFIGDIR; thư mục tạm mới này đã được dọn sau kiểm chứng. Wrapper train và Agent đặt MPLCONFIGDIR trong runtime/cache để các lần chạy sau không cần đường dẫn đó.
