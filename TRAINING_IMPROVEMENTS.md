# Four shared training changes — 10 November 2026

Implemented in the shared Agent and all 13 adapters: Chess, Xiangqi, Go, Agon,
Checker, Shogi, WatermelonChess, MuTorere, Hex, GameOfY, ScoreFour, Havannah and
MiniHexchess. These are implementation changes, not evidence of stronger play.

## 1. Count and budget actor learning explicitly

`DiscreteSAC.update()` remains one critic update and, after warmup, one actor
update. `train_updates(requested, batch_size=16)` is the orchestration API. It
honors the requested count while ensuring the learner has reached its minimum
**cumulative** actor budget on usable replay. It does not charge a new minimum
for each later game. Empty/rejected replay reports an unmet budget and does not
advance counters.

New defaults are `sac_critic_warmup=32` and `sac_min_actor_updates=32`. Thus a
fresh learner needs at least 64 successful updates: 32 critic-only, then 32 with
actor learning. This may reuse a small buffer many times; more updates do not
replace collecting sufficient experience. Chess's new report default is 64
updates per elite. The other report/CLI collection loops use the same helper.

Metrics include critic/actor counters, actual versus requested work, replay
size, entropy, entropy divided by log(number of allowed actions), and
`KL(actor || frozen_prior)`. Entropy/KL diagnostics use the first sampled
transition, not the entire replay. SAC checkpoints persist the budget and exact
counters. For old checkpoints, actor count is inferred from the historical
32-update warmup. Counters record successful optimizer steps, not proof of a
performance gain.

## 2. Mask padding throughout the encoder and readout

Every action encoder now supplies `candidates['node_mask']`, a boolean vector
over nodes. Hex marks the actual n-by-n board within the 13-by-13 tensor;
GameOfY marks its actual points within 190 slots; Havannah marks its actual
hexagonal board within 271 slots. All other current adapters
mark every node active, including valid isolated nodes and Shogi hand slots.

With `node_pooling='masked'`, inactive input and incidence rows, including
optional evolved incidence, are masked. Inactive embeddings are zeroed after
each residual stage. Global-action embeddings, the value head and candidate
context exclude padding. A missing mask means all nodes are valid for generic
callers. An all-zero or invalid supplied mask is rejected. `node_pooling='all'`
retains the historical unmasked behavior for legacy artifacts or an ablation.

## 3. Select HGNN normalization without changing parameter shapes

`hgnn_normalization='symmetric'` implements
`Dv^(-1/2) H De^(-1) H.T Dv^(-1/2) X`, followed by Linear/ReLU.
`'mean'` retains `Dv^(-1) H De^(-1) H.T X`. Degrees are clamped at one to handle
isolated nodes; the residual path remains. All game configurations and the
shared `agent_config.json` default to `symmetric` for new models.

The two settings, plus node pooling, are recorded in `network_config` for
actors, all SAC copies, ESP archives and elites. Old artifacts missing these
fields load explicitly as `mean` / `all`. Loading an old checkpoint does not
upgrade its numerical behavior. To compare a new mode with an existing model,
create a new session with the desired settings and explicitly copy its weights;
use a fresh optimizer/run and record this as a warm start, not an exact resume.

For a controlled ablation, supply a per-game `TrainingConfig` with
`hgnn_normalization='mean'` or `'symmetric'` to its supervised training function.
Hold pooling, features, H, seed, splits and update budget fixed. Fit/select on
train/validation; evaluate the chosen configuration once on test. The generic
`Data.train` command evaluates test, so do not use repeated `Data.train` runs to
select a normalization by its test score.

## 4. Gentler mutation and measurable behavior drift

New configs reduce `evolution_mutation_std` from 0.02 to 0.01; mutation rate
remains 0.1. Explicit configurations and existing archives retain their saved
sigma. The first offspring in every module is an exact clone of the chosen
parent (or archived champion during a burst); `parent_preserved` records this.
Uniform crossover and modulewise mean inheritance remain the ESP operators.
Lower sigma alone does not prevent destructive crossover or averaging.

With `evolution_diagnostics=True`, every population evaluator provides the same
bounded validation probe (first at most 64 positions) to the shared core.
It measures CE, accuracy, normalized entropy and
`KL(reference || candidate)` at these stages:

1. Before training.
2. After training, compared with the assembled agents before training.
3. After module inheritance/reassembly, compared with the trained agents.
4. After selection/crossover, compared with the evaluated agents.
5. After mutation, compared with the same offspring before Gaussian noise.

Stages 2–3 apply when a preparation/training callback is supplied, as in Chess's
memetic report pipeline. Pure ESP adapters report stages 1, 4 and 5. Probes do
not consume search RNG, use test data, change fitness or select offspring.
`population.pt` stores `behavior_diagnostics` and `parent_preserved`; adapter
CLIs also write `behavior_diagnostics.json`. Chess includes them in its cycle
and population summary JSON. These probes quantify drift, not playing strength.

## Compatibility and running

New per-game configuration fields are shared in meaning. Existing `.pt`, replay,
datasets and historical run reports are preserved. Active demonstration cells
now call `train_updates`; edited cells have stale outputs cleared. The historical
Chess notebook can still read its saved run; starting a new experiment requires
its normal new-run settings. Saved protocol budgets remain visible on resume.

Use the existing macOS environment with PyTorch, python-chess and pyffish to run
`python -B -m unittest discover -s tests -v`, then the corresponding command for
each game's `tests/` directory. Oracle tests may additionally require Java or a
game engine. Regression tests cover the explicit propagation matrices,
gradients, padding invariance (also with evolved edges), all adapter masks,
legacy checkpoint behavior, SAC budgets/counters and RNG-neutral ESP probes.
