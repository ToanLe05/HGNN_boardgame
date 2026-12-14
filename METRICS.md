# Metric protocol for all 16 games

Shared implementations: `hgnn_boardgame/metrics.py` and `game_metrics.py`.
Every existing game package exposes the same API through its own `metrics.py`:
Chess, Xiangqi, Go, Agon, Checker, Shogi, WatermelonChess, MuTorere, Hex,
GameOfY, ScoreFour, Havannah, MiniHexchess, Bizingo, Toono and Qubic.

## Metrics and their denominators

| Goal | Output | Protocol |
| --- | --- | --- |
| Supervised learning | validation CE, accuracy, value MSE/MAE, value label count | Explicitly tagged validation only; fixed dataset fingerprint |
| Playing strength | score `(wins + 0.5*draws)/games`, W/D/L | Frozen opponents; identical opening snapshots, both seats, greedy one-forward inference |
| Learning efficiency | score versus environment steps and training seconds | Cumulative actor/critic updates and separate evaluation costs |
| Zero-shot | initial target score and delta versus scratch | Target environment steps, all target optimizer steps and training time must be zero |
| Fine-tuning | final score delta and paired curve deltas | Identical target step milestones, actor/critic/total optimizer budgets, opponent and inference protocol |
| Transfer speed | trapezoidal AUC, normalized AUC, first observed threshold | Same complete evaluation schedule; no extrapolation or interpolated threshold crossing |
| Forgetting | source score before minus source score after | Same source game, openings, frozen opponents and inference protocol |

Population-relative fitness remains a search objective. Its wins-only component
and puzzle accuracy are not relabeled as fixed-opponent playing strength.
Validation probes introduced previously remain distinct from match evaluation.

## Fixed-opponent evaluation

For any package, replace `Hex` below with the intended game:

```sh
python -B -m Hex.metrics --checkpoint path/to/candidate.pt \
  --opponent path/to/frozen_reference.pt --max-plies 170 \
  --board-kwargs '{"size": 9}' --output path/to/evaluation.json
```

Repeat `--opponent` to use a fixed pool. `--openings` accepts a JSON list of
observation snapshots in the game's replay format (Chess: root FEN plus UCI
history; other games: their `snapshot()` format). Without it, one default
starting position is used. Use a larger frozen schedule for meaningful results.
An opening already terminal is rejected. `--board-kwargs` uses that game's Board
constructor, e.g. Go size/komi or GameOfY variant/size, and applies only when
constructing default openings. Checkpoint loading validates the game metadata.

The evaluator deep-copies and freezes opponents once. Each opening/opponent is
played with the candidate in both seats. No fitting, epsilon exploration,
search, or engine teacher is used. The declared inference budget is **one neural
forward per decision**, not a claim that different architectures have identical
FLOPs or wall-clock latency. Reports retain actual inference/evaluation seconds,
opening snapshots, checkpoint state hashes, network behavior configuration and
the protocol fingerprint.

If any game is truncated, the main score is **null**. Completed-game W/D/L and
`completed_score` are diagnostic only; incomplete schedules cannot enter learning
curves. Truncation is never assigned half a point. Evaluation exceptions are
errors, not losses. The current evaluator supports deterministic neural-policy
opponents; an engine-time/node-budget evaluator would be a separate protocol.

## Validation metrics

```python
from Hex.metrics import validation_metrics
from Hex.supervised import read_rows, cache_row

samples = [cache_row(r) for r in read_rows(dataset) if r['split'] == 'validation']
validation = validation_metrics(session.agent, samples)
```

Chess uses its existing puzzle loader/filter before `cache_row`; its samples
have the same metric contract. No-label value samples are excluded, and MSE/MAE
are null when no value labels exist. Supervised trainers and `Data.train` now
write `validation_standard` alongside their existing reports, plus epoch timing,
training examples and supervised optimizer counts. Offline supervised examples
are not counted as environment interactions.

## Training telemetry and fixed evaluation hooks

Rollouts report `environment_steps` and `elapsed_seconds`. One environment step
means one applied game action, including an opponent move; a full multi-jump
Checker action or Shogi declaration is one action. Opening setup is not charged.
Truncated rollouts are counted even though their unfinished episodes are not
committed to replay. CLI/report collection paths call
`learner.record_collection(game)` before deciding whether a game can enter replay.
Call this method explicitly when implementing a custom collection loop.

SAC `training_state()` persists environment steps, collection/update time,
collected games, actor and critic counters. Historical checkpoints missing the
environment/time fields expose **null**, not a fabricated zero. Evaluation time
and evaluation environment steps are reported separately and never added to the
training learner. Source pretraining and supervised target updates must be
accounted for explicitly in transfer provenance/total target updates.

All non-Chess report `run()` functions accept `metric_evaluator=` and retain
fixed evaluations before RL and after each collection/update iteration. Chess's
`ReportExperiment(..., metric_evaluator=...)` evaluates the selected rank 1 each
cycle, with per-cycle training step/update/time totals. Reattach the identical
evaluator explicitly after resuming a Chess report. Fixed match evaluation is
opt-in because its game budget can exceed the cost of a short training run;
without an evaluator, no strength result is invented. Use the common runner
below when you need strict transfer/scratch milestone matching.

## Transfer curves and forgetting

```python
from Hex.metrics import LearningCurve, compare_transfer, forgetting_metrics, write_report

curve = LearningCurve('Hex', 'transfer', [0, 1000, 2000], {
    'source_game': 'source game', 'source_checkpoint': 'source.pt',
    'mapping': 'documented target-compatible weight mapping',
})
# Before any target fitting or collection:
curve.record(evaluator.evaluate(transferred_agent), environment_steps=0,
             training_seconds=0, actor_updates=0, critic_updates=0, target_updates=0)
# At each predeclared milestone, evaluate and record cumulative counters.
# target_updates includes supervised + actor + critic optimizer steps on target.
# Build scratch on the same target data schedule and budgets.
write_report('transfer_curve.json', curve.report())
# Once BOTH full schedules exist:
comparison = compare_transfer(transfer_curve, scratch_curve, threshold=0.6)
forgetting = forgetting_metrics(source_before, source_after)
```

`train_with_metrics(evaluator, fresh_learner, schedule, collect, arm=...,
provenance=..., updates=64)` is exported by every game metric module. The
collector receives the remaining step allowance and returns a game dict. It
must respect the allowance, report elapsed time, and provide rows for complete
episodes. The runner refuses overshoot/no-progress, evaluates the zero-update
point first, logs the same schedule, and excludes evaluation work from training
counters. If a milestone cuts an episode, it is marked truncated; do not invent
terminal rewards or move that partial episode into replay. Choose milestones
and collection policies deliberately so this truncation does not dominate.

Comparison validates saved JSON curves again, requires complete matching
schedules, identical frozen evaluation protocol, and equal environment/actor/
critic/total target-update budgets at each milestone. Unknown historical
counters cannot be used as zero-shot evidence. The supplied provenance documents
where transferred weights came from; metrics do not construct a transfer mapping
or prove an externally supplied checkpoint never saw target data.

Time AUC is reported over **each arm's own observed time range**, with that range
included. The direct AUC delta is only computed on the common environment-step
schedule. Do not compare raw time AUCs with unequal horizons. Threshold results
are null when never reached. Forgetting is positive for degradation and negative
for improvement; evaluate a source-compatible model before and after fine-tuning.

```sh
python -B -m hgnn_boardgame.metrics compare-transfer \
  --transfer transfer_curve.json --scratch scratch_curve.json \
  --threshold 0.6 --output comparison.json
python -B -m hgnn_boardgame.metrics forgetting \
  --before source_before.json --after source_after.json --output forgetting.json
```

These commands summarize measurements; they do not select hyperparameters or
claim statistical significance. For scientific conclusions, repeat matched
experiments across seeds and sufficient fixed openings/opponents. Keep test
locked until the configuration and evaluation protocol have been finalized.

## Chi tiết replay cho các game ngoài Chess

Replay SAC native và replay của Experiments ghi `agent_side` (`player_1` hoặc
`player_2` theo luật của game), `ply`, `behavior_probability`, `behavior_seed`
và `behavior_temperature` khi có. Xác suất là xác suất thực của nước đã chọn
(greedy bằng 1, random đều bằng 1 chia số nước hợp lệ). Buffer tiếp tục dùng
các trường transition cũ để học SAC.

`control.obs` và `control.end` đo trạng thái trước hành động và trạng thái
kế tiếp cùng phía hoặc trạng thái kết thúc. Cả hai nhóm `agent` và `opponent`
đều phân loại theo màu của agent trong dòng đó: `empty`, `ally_occupied`,
`enemy_occupied`, cộng thành `total`. Một ô chỉ đếm một lần cho mỗi bên.
Dòng kết thúc có `control.game` gồm số vị trí, tổng và trung bình trên vị trí
bắt đầu rollout rồi sau từng nửa nước, kể cả vị trí cuối.

`control.definition` ghi tên game và phiên bản cách đo. Go đếm quân và vùng
trống bao kín theo quy tắc diện tích, cộng quân có thể bắt ngay sau kiểm tra
superko. Hex, Game of Y và Havannah đếm quân cùng các ô trống kề. Qubic và
Score Four đếm quân cùng ô khả dụng trên đường thắng còn mở của bên đó
(Score Four xét vị trí thả theo trọng lực). Game di chuyển dùng ô đích và ô
quân có thể bắt theo luật cục bộ, gồm quân bị kẹp hoặc bị nhảy qua. Shogi
gồm ô thả quân nhưng loại ô biểu diễn quân trong tay khỏi tổng. Các game di
chuyển không dùng khái niệm ô đồng minh được bảo vệ của Chess; mục ô đồng
minh có thể bằng 0 theo định nghĩa đó. Chỉ nên so trực tiếp số đo có cùng
`definition`.

Định dạng gzip là danh sách transition. Khi nạp replay cũ, code dựng lại số
ô từ lịch sử bàn cờ, giữ xác suất và seed không biết ở dạng `null`, và bỏ
thống kê ô theo ván nếu thiếu mốc bắt đầu rollout. Experiments lưu replay
Othello qua buffer dùng chung.

## Thời gian chọn nước trong replay

`decision_seconds` ghi số giây thực tế từ lúc bắt đầu chọn nước đến khi có
nước đi, gồm chuẩn bị đầu vào, suy luận hoặc tìm kiếm và chọn hành động.
Việc áp dụng nước, tính thưởng và ghi buffer nằm ngoài khoảng đo.

Dòng kết thúc của mỗi bên lưu `game_timing.move_decision_seconds` theo thứ
tự các nước đã chơi của cả hai bên và `game_timing.mean_decision_seconds`
là trung bình của chuỗi đó. `game_start_ply` chỉ vị trí bắt đầu đo, sau các
nước khai cuộc đã đặt trước. Các báo cáo ván có hai trường thời gian này
ở cấp ván để đối chiếu với `moves`. Buffer cũ chưa đo thời gian có giá trị
`null` khi nạp. Ván dở chỉ có số đo cho các nước thực tế đã chơi trong báo
cáo và tiếp tục được loại khỏi replay huấn luyện.

Trong luồng ESP, bật `report.save_replay` để lưu buffer của từng agent sau
mỗi vòng SAC vào `generation_XX/replay/round_XX`. Báo cáo generation ghi
đường dẫn tương đối của file replay ở mục cập nhật của agent.

## Báo cáo thí nghiệm chuyển giao giữa các game

`python -B -m Experiments.cross_game run ...` lưu `metrics_report.md` và
`metrics_report.json` cùng kết quả. Dùng
`python -B -m Experiments.cross_game report --run <thu_muc_ket_qua>` để xuất lại
từ log. Báo cáo lấy zero-shot, AUC và mốc đạt ngưỡng từ các checkpoint theo
ngân sách tương tác. Kết quả cuối lấy từ panel held-out tại K. Báo cáo chia
theo họ game và ghi chi phí thích nghi, chấm checkpoint và huấn luyện nguồn.
Xem [cách chạy và định nghĩa từng metric](Experiments/cross_game/README.md#báo-cáo).
