> Bố cục đa game: chạy CLI từ gốc dự án; import đặc thù là `Chess.*`. `agent_config.json` nằm ở gốc, artifact cờ vua nằm trong `Chess/`. Lõi thuật toán Agent ở `hgnn_boardgame/`.

# Lưu cấu trúc agent và thống kê self-play

## Kết quả rà soát

Trước sửa, `state_dict` đã chứa trọng số HGNN, MLP policy/value và ma trận incidence tiến hóa. Tuy nhiên checkpoint thiếu cấu hình để dựng lại mạng, caller phải biết hidden_dim; chưa có thống kê kiểm soát ô. Nay checkpoint lưu `network_config`, mô tả phép truyền tin, phiên bản biểu diễn, cờ dùng topology tiến hóa, toàn bộ trọng số/buffer, optimizer, tiến độ và `control_statistics`. File được ghi qua file tạm rồi thay thế; kiểm thử lỗi ghi xác nhận checkpoint cũ còn nguyên.

Hypergraph theo trạng thái không phải một ma trận cố định của agent: nó được dựng từ bàn cờ theo `representation_version`. Checkpoint lưu phiên bản/quy ước, còn incidence tiến hóa cố định nằm trong state_dict. Phục hồi vẫn cần mã Python tương thích; đây không phải bản đóng gói độc lập với mã nguồn. Trọng số cũ v3 được suy ra cấu trúc cũ, không gán cấu trúc mới tùy ý.

## Cấu hình mạng

`agent_config.json` là cấu hình đầu vào mặc định của huấn luyện puzzle; có thể truyền file khác bằng `supervised --config ...`:

- `hidden_dim`: chiều embedding các lớp HGNN.
- `hgnn_depth`: số lớp HGNN, tối thiểu 2; có kết nối residual và ReLU.
- `num_evolved_hyperedges`: số cột incidence thử nghiệm; không bật topology tiến hóa mặc định.
- `policy_hidden_dims`: chiều từng lớp ẩn MLP policy, ví dụ `[128, 64, 32]`.
- `value_hidden_dims`: chiều từng lớp ẩn value; `[]` là một lớp tuyến tính, đầu ra luôn tanh.
- `dnn_activation`: relu, tanh hoặc gelu cho các lớp ẩn MLP.

Self-play khôi phục cấu trúc **từ checkpoint đầu vào**. Chỉnh config không tự thay cấu trúc của weights đã học. Checkpoint mới chứa cấu hình của mạng thực tế; nếu config và mạng đang chạy không khớp, save từ chối.

```python
from Chess.checkpoints import session_from_checkpoint
session = session_from_checkpoint('agent_storage_audit_20261106/agent_0.pt')
print(session.config.network_config())
print(session.control_statistics['mean_per_game'])

from Chess.replay_rl import DiscreteSAC
learner = DiscreteSAC.from_checkpoint('path/to/learner_0.pt')
# Replay là file riêng. Không tái dùng replay nếu đã đổi đối thủ self-play.
```

`load_checkpoint(session, path)` dựng lại agent/optimizer trong session; phải gọi trước khi tạo learner SAC hoặc giữ tham chiếu riêng tới model. Full SAC checkpoint lưu cả sáu mạng actor/reference/Q/target, các optimizer, RNG và thống kê. Nó phục hồi bộ học, chưa phục hồi tự động lịch vòng self-play hay bản sao đối thủ.

## Định nghĩa kiểm soát ô

Kiểm soát = hợp của các ô bị các quân cùng bên **tấn công**, mỗi ô chỉ đếm một lần cho bên đó. Theo `python-chess.board.attacks`, quân bị ghim vẫn tạo ô tấn công; tốt kiểm soát ô chéo, không tính nước tiến tốt hoặc nhập thành. Ô có quân cùng màu có thể là ô được bảo vệ. Đây khác tập nước đi hợp lệ dùng tạo hyperedge.

Lấy mẫu vị trí sau khai cuộc thiết lập, rồi sau từng nửa nước đi, bao gồm vị trí kết thúc. Mỗi ván dài N nửa nước kể từ khai cuộc có N+1 mẫu. Chỉ tính ván kết thúc hợp lệ, có log nước đi và FEN cuối khớp.

Mỗi vị trí lưu hai nhóm `agent` và `opponent` (bên nào tạo vùng kiểm soát). Trong cả hai nhóm, occupancy luôn xét theo màu **agent đang được thống kê**:

| Trường | Ý nghĩa |
|---|---|
| total | Tổng số ô được bên đó kiểm soát |
| ally_occupied | Ô có quân của agent |
| enemy_occupied | Ô có quân đối thủ của agent |
| empty | Ô trống |

Ba nhóm occupancy cộng đúng bằng total. Một ô có thể được cả hai bên kiểm soát; không trừ nhau. `mean_per_game` là trung bình các trung bình từng ván, cho mỗi ván trọng số bằng nhau. `mean_per_position` là tổng các số đếm chia tổng số vị trí, nên ván dài có trọng số lớn hơn. Lưu cả tử số, số ván, số vị trí và số ván mỗi màu để tiếp tục cộng dồn chính xác sau khi nạp.

Thống kê riêng cho mỗi learner khi chính learner đó chơi, không gộp thêm ván mà bản sao đóng băng của nó làm đối thủ. Đây là lịch sử thu thập self-play qua các phiên bản weights, **không phải đánh giá độc lập của checkpoint cuối cùng**. Chưa có ván thì thống kê rỗng, không báo trung bình bằng 0.

## Dữ liệu đã bổ sung

Đã tái dựng thống kê từ 4 ván trong `audit_selfplay_20261106/training_log.json`, không chạy train lại. Hai checkpoint bổ sung và JSON dễ đọc nằm tại `agent_storage_audit_20261106/`; checkpoint gốc giữ nguyên, kiểm tra mọi tensor weights/buffer đều bằng bản gốc.

Trung bình đều theo ván (mỗi agent 2 ván, 1 trắng và 1 đen):

| Agent | Tổng ô agent kiểm soát | Có quân đồng minh | Có quân đối thủ | Ô trống |
|---|---:|---:|---:|---:|
| 0 | 20,669 | 4,825 | 0,688 | 15,157 |
| 1 | 17,534 | 3,546 | 0,503 | 13,485 |

JSON/checkpoint cũng chứa thống kê vùng kiểm soát của đối thủ. Số liệu trên mô tả mẫu ván đã lưu, không dùng để kết luận agent nào mạnh hơn.

Kiểm chứng: 31 kiểm thử đạt, gồm mạng HGNN 4 lớp + policy/value MLP tùy chỉnh, khôi phục cấu trúc tự động, so sánh mọi weights/buffer/optimizer và logits/value trước–sau lưu, full SAC round-trip, chống ghi hỏng checkpoint, đếm ô chồng lấp, đổi màu, phân nhóm occupancy, hai cách tính trung bình và tích hợp vào self-play.
