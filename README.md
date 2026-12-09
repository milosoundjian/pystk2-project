# PySTK2 PPO project

Train a SuperTuxKart agent with Stable-Baselines3 PPO. Each race contains one
learning kart and three built-in AI opponents at the default difficulty (2).
The policy uses the multi-discrete action space and dictionary observations.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
from the repository root:

```sh
uv sync --locked
```

Python 3.12 is selected by `.python-version`. uv manages `.venv` and installs
the project in editable mode. No activation or `PYTHONPATH` changes are needed.
The first race may download SuperTuxKart assets.

## Train

```sh
uv run pystk2-train --config configs/ppo.toml
# Equivalent module command:
uv run python -m pystk2_project.training --config configs/ppo.toml
```

Edit `configs/ppo.toml` to set the budget, seed, parallel race count, track,
and PPO parameters. `num_kart = 4` means four karts in each race;
`n_envs` controls the number of independent races. Starting positions are random.
The default trains on `lighthouse` first. Remove `track` to select random tracks
at each reset once the agent can drive reliably.

The initial configuration uses one training worker and a separate evaluation
worker, both spawned as separate processes. Increase `n_envs` after checking
CPU and memory use. The baseline uses CPU training, SB3's `MultiInputPolicy`,
and continuous-observation normalization (rewards are not normalized). A shared observation wrapper removes
text metadata (`kart_type`), retaining the continuous and discrete fields.

Each run creates a new directory under `runs/` containing:

- `config.toml`: the input configuration.
- `config.json`: effective settings, including command-line budget overrides.
- `metadata.json`: SB3 version and resume checkpoint.
- `checkpoints/`: periodic resumable PPO checkpoints.
- `best/best_model.zip`: best policy by finish rate, then position, then completion steps.
- `evaluations/`: evaluation rewards and episode lengths.
- `tensorboard/`: training logs.
- `final_model.zip`: model at the end of training.
- `*.normalization.npz`: matching statistics beside each checkpoint, including the best model.

Keep each model and its normalization companion together. Evaluation, resume,
and export load the companion automatically and fail if required statistics
are missing. Inference uses frozen statistics; only training updates them.

```sh
# Short run (PPO rounds the budget up to complete rollout batches)
uv run pystk2-train --timesteps 4096 --run-dir runs/ppo-smoke

# Continue an existing checkpoint into a new output directory
uv run pystk2-train --resume runs/ppo-smoke/final_model.zip --timesteps 100000

# Inspect learning curves
uv run tensorboard --logdir runs
```

Resume restores the policy and optimizer; it does not restore an in-progress
race or provide an exact replay of the original random state. PPO settings in the supplied configuration override checkpoint hyperparameters
when resuming, including learning rate and entropy coefficient. `--timesteps`
is the additional training budget. Output directories must not already exist.

## Evaluate

```sh
uv run python -m pystk2_project.training.evaluate \
  --model runs/ppo-smoke/final_model.zip \
  --config runs/ppo-smoke/config.toml \
  --episodes 10 --seed 10042 \
  --output runs/ppo-smoke/evaluation.json
```

Use `--track lighthouse` to evaluate a specific track, including one excluded
from training. Evaluation uses deterministic policy actions against three AI
opponents and reports episode rewards and lengths. It also reports per-episode progress, finish status, finishing position,
maximum consecutive steps without forward progress, and button usage.
It does not yet report lap times. During training, evaluation uses the training track configuration and the same
fixed seed set each time. Resumed policies are evaluated before learning; fresh policies start updates
immediately. Periodic evaluation runs at the configured interval.

### Watch the training evaluation environment

```sh
uv run python -m pystk2_project.training.evaluate \
  --model runs/ppo-gated-recovery/best/best_model.zip \
  --config runs/ppo-gated-recovery/config.toml \
  --episodes 3 --render
```

This opens the game using the single-agent training environment, frozen
normalization statistics, and checkpoint recovery settings. Unlike the race
CLI, it does not explicitly assign a different kart model. It prints cumulative
episode rewards, lengths, and finish flags after the evaluation.

## Export and watch the actor

```sh
uv run python -m pystk2_project.training.export \
  --model runs/ppo-smoke/final_model.zip

uv run pystk2 race --num-karts 4 dist/submission
# Run without the game window:
uv run pystk2 race --hide --num-karts 4 dist/submission
# Inspect through the web dashboard:
uv run pystk2 race --hide --web --num-karts 4 dist/submission
```

Open <http://localhost:8050> for the dashboard. The actor loads its checkpoint
on CPU and chooses deterministic actions. Export creates `dist/submission/`
with only the shim, inference modules, `normalization.npz`, and `pystk_actor.pth`. That conventional
filename contains an SB3 ZIP archive. Export refuses to overwrite an existing
directory; use `--output PATH` for subsequent exports.

## Submit to ML-Arena

Check the exported files before uploading:

```sh
uv run scripts/check_submission.py
```

The checker defaults to `dist/submission/`. Its standalone uv environment pins
the platform runtime, including PySTK2 Gymnasium 0.10.0 and SB3 2.9.0. Local
training uses PySTK2 Gymnasium >=0.10.1, so this check is needed even if local
races work. The checker validates files and runs a short platform-style race.

Set `player_name` in `src/pystk2_project/pystk_actor.py` before exporting if you
want a name other than `PPO`. Create an API key from your ML-Arena profile and
store it in `.env` at the repository root:

```dotenv
MLARENA_API_KEY=your_api_key
```

```sh
uv run scripts/submit.py
```

**This uploads and deploys a submission**, then follows its evaluation logs.
The script also accepts the API key from the environment or prompts for it.
Keep credentials out of version control. The submission ID is saved in
`.mlarena_submission`; deployed submissions cause a new submission to be
created on the next call.

Both scripts accept an optional agent directory as their first argument.
Use `--help` for all options, including the submitter's `--name`, `--new`,
`--submission-id`, and `--no-wait` flags.

For manual uploads, upload the flat files inside `dist/submission/` and select
the SuperTuxKart runtime. The included checker enforces at most 10 files,
100 MB total, 3 GB peak memory, and 1 second per step. Check the
[challenge page](https://ml-arena.com/viewchallenge/169) for current limits.

## Repository layout

```text
configs/ppo.toml                  # Experiment settings
src/pystk2_project/
    agent.py                      # Unmodified platform compatibility shim
    pystk_actor.py                # Environment configuration and actor factory
    actors.py                     # Load SB3 policy for inference
    observations.py               # Shared numeric observation filtering
    learn.py                      # Training command compatibility entry point
    training/
        config.py                 # Configuration loading
        envs.py                   # Shared race factory and worker isolation
        train.py                  # PPO, logging, evaluation, checkpointing
        evaluate.py               # Standalone checkpoint evaluation
        export.py                 # Flat submission export
        normalization.py          # Checkpoint normalization statistics
        metrics.py                # Episode diagnostics and paired saving
scripts/                          # Standalone platform checker and submitter
runs/                             # Generated experiments; ignored by Git
dist/submission/                  # Exported inference files; ignored by Git
```

Keep training in Python modules. Add notebooks for observation exploration or
plotting saved results when needed; import shared code instead of duplicating
preprocessing. Use relative imports in inference modules so flat uploads work.
If you add inference modules, include them in the exporter's file list. Leave
`agent.py` unchanged.

Manage dependencies with `uv add PACKAGE` or `uv add --dev PACKAGE`. Commit
`pyproject.toml`, `uv.lock`, configuration files, and `.python-version`.
Build distributions with `uv build`.

Run the lightweight pipeline checks with:

```sh
uv run python -m unittest discover -s tests
```

### Categorical observation compatibility

The shared observation wrapper clamps categorical values to the environment's
declared ranges before SB3 one-hot encoding. It warns once per offending index
per worker, including the original value and allowed range. This prevents
`Class values must be smaller than num_classes` without changing checkpoint
shapes, but merges overflow values into the nearest valid category. Non-finite
or fractional category values still raise an explicit error. Keep these warnings
when diagnosing upstream observation-space mismatches.

## Learning a driving baseline

Start a fresh run for the normalized single-track configuration; do not resume
an old unnormalized model with these settings:

```sh
uv run pystk2-train --run-dir runs/ppo-normalized-lighthouse
```

TensorBoard's `race/` group reports episode progress, finish rate (`finished`),
position, maximum consecutive steps with less than 0.01 units of progress, and
brake/drift/fire/nitro/rescue usage fractions. These metrics do not themselves change the reward or truncate stuck episodes.

If full controls still prevent useful exploration, copy the configuration and
set `driving_only = true` in `[training]`. This exposes only acceleration and
steering; the five buttons are held off. Start a new run. Export automatically
includes the matching action wrapper. Returning to full controls changes the
policy output shape and requires another fresh policy; automatic transfer
between stages is not implemented.

Resuming checks the checkpoint's preprocessing/action settings against the
configuration. To resume an older unnormalized run, explicitly set
`normalize = false` and `driving_only = false` in its configuration.

### Recover from getting stuck without recovery spam

The default configuration enables gated recovery:

```toml
[training.recovery]
enabled = true
stuck_steps = 90
cooldown_steps = 150
min_progress = 1.0
```

The gate watches raw `distance_down_track` before normalization. Advancing at
least one distance unit resets the stall timer. After 90 steps without that
progress, one rescue pulse is allowed, followed by at least 150 steps of cooldown.
Thresholds are simulation steps, not seconds. Progress monitoring restarts after
rescue to accommodate being moved backwards.

With full controls, the policy must request rescue while the gate is open. With
`driving_only = true`, recovery happens automatically when eligible. The same
observation/action wrapper runs during training, evaluation, and exported races,
including the platform shim. `race/rescue_count` logs executed rescue pulses;
`race/rescue_fraction` records their share of steps. These count requested pulses
sent to the simulator, which may ignore a pulse in some game states.

Gated recovery takes precedence over `disable_rescue`. To restore a complete ban,
set recovery `enabled = false` and `disable_rescue = true`. Recovery gating does not itself change rewards or terminate stuck episodes.
The separate `[reward]` configuration controls reward shaping.

Start a fresh driving-only run with the current configuration:

```sh
uv run pystk2-train --run-dir runs/ppo-gated-recovery
```

You may also resume a checkpoint with the same normalization and driving-only
settings. Recovery settings may change on resume without changing policy shapes.
The checkpoint stores the new settings, which evaluation and export reproduce.
Existing exported directories retain their previous behavior until you export a
new checkpoint. Returning from driving-only to full controls still requires a
fresh policy; automatic policy transfer is not implemented.

### Final race position in TensorBoard

`race/final_position` is the mean position at the end of training episodes in
the logging interval; `eval/final_position` is the mean over evaluation episodes.
Lower is better: 1 is first, 4 is last. For time-limited episodes this is the
position at timeout, not a completed-race placement. Use `race/finished` and
`eval/finish_rate` to distinguish completed races. These metrics appear after
episodes end; evaluation metrics appear at the configured evaluation interval.
Restart or resume training to load the updated logging code.

## Fine-tune for competitive racing

The default configuration now uses a racing reward:

- `0.1 × forward progress` per step.
- `-0.1` per step, including when stationary.
- On finishing: `100 + 50 × (4 - position)`.

The original per-step position bonus is removed. Normalization, recovery gating,
AI difficulty, and observation/action spaces are unchanged. Rewards from this
configuration cannot be compared directly with older episode-return curves.
Use finish rate, mean position, and completion steps for comparisons. Set
`[reward] enabled = false` to use the original reward as a control experiment.
Reward changes apply only to training/evaluation; no reward wrapper is needed
for exported inference.

Fine-tune the existing driver in a new run directory:

```sh
uv run pystk2-train --config configs/ppo.toml \
  --resume runs/ppo-gated-recovery/best/best_model.zip \
  --run-dir runs/ppo-racing-finetune
```

On resume, all `[ppo]` settings now override the checkpoint settings. Defaults
use learning rate `0.0001` and entropy coefficient `0.001`. Optimizer state is
restored, but the learning-rate schedule uses the new configuration. The critic
will need to adapt to the changed reward. Keep the original run for comparison.

Checkpoint selection in `best/` is lexicographic: higher finish rate, then lower
mean final position, then fewer mean steps among completed races. The resumed starting
policy is evaluated before updates, so it remains eligible. Fresh random policies
skip the initial benchmark and begin training immediately.
`best/selection.json` describes the selected checkpoint and evaluation seed.
`eval/completion_steps` reports the finished-episode mean length (simulation
steps, not wall-clock seconds). No completion-time value is logged when no
evaluation episodes finish.

New diagnostics include `race/mean_speed`, `race/throttle_brake_fraction`,
`race/episode_steps`, and their speed/control counterparts under `eval/`.
Throttle/brake overlap counts steps with positive acceleration and braking
together; it does not automatically penalize them. Evaluation details, including
finish flags and positions, are saved in `evaluations/evaluations.npz`.

## Independent all-track runs on remote machines

Use `configs/ppo-all-tracks.toml` on **every machine**. It trains on all installed
eligible race tracks from the start (17 of the 21 installed tracks), with no
single-track curriculum. One shuffled cycle includes each track once per worker.
This balances episodes, not simulation steps: longer tracks consume more steps.
`coverage/train/<track>/episodes` and `/steps` show completed-episode coverage.
`train_tracks.json` and `eval_tracks.json` record resolved track lists.

All machines use four karts, AI difficulty 2, the explicitly selected `tux` kart,
the same reward, and checkpoint-compatible observation/action processing. Keep
these settings identical when comparing learning rate and seed experiments. Fresh policies begin learning immediately; resumed policies first run a baseline
benchmark. Evaluation runs every 100,000 training steps, with three episodes per
track, and prints track/episode progress. Small CPU policies use one PyTorch
thread by default (`run.torch_threads`) to avoid excessive threading overhead.

Independent runs are appropriate for a learning-rate/seed sweep. They do not
synchronize weights or combine experience. Choose one validated winner; do not
average policy weights. A useful first grid is learning rates `0.0001` and
`0.0002`, each with training seeds `42`, `43`, and `44`. Keep the additional
step budget and worker count the same across the grid.

### Prepare each machine

Copy the same source, `configs/`, `pyproject.toml`, `uv.lock`, and
`.python-version`. Install dependencies with `uv sync --locked`. Copy one
**identical starting checkpoint and its normalization companion** to every
machine, for example:

```text
checkpoints/bootstrap/best_model.zip
checkpoints/bootstrap/best_model.normalization.npz
```

Do not rename just one file: the companion must share the checkpoint stem.
Do not copy the macOS `.venv` to Linux; recreate it with uv. Use a persistent
terminal/session on each machine so disconnecting does not end training.
Run metadata records the host, versions, effective configuration, source hash,
and hashes of the starting policy/statistics. This project does not provision
remote machines or start jobs on them.

### Launch one independent run

```sh
uv run pystk2-train --config configs/ppo-all-tracks.toml \
  --resume checkpoints/bootstrap/best_model.zip \
  --learning-rate 0.0002 --seed 42 --n-envs 1 \
  --timesteps 3000000 \
  --run-dir runs/all-lr2e4-seed42
```

On other machines, choose another learning-rate/seed pair and a matching output
name. Every pair still trains on all tracks. `--n-envs` controls independent races
within one machine, separately from independent training jobs across machines.
Resuming now applies the specified training seed as well as PPO overrides.
`config.json` contains effective settings after CLI overrides; `config.toml` is
the input file. Existing checkpoints are not changed. Expect an initial drop in
overall finish rate when introducing unfamiliar tracks.

### Evaluate every candidate on the same validation benchmark

Each run selects its own checkpoints using fixed selection seeds. To compare
machines, evaluate each run's best checkpoint with the same configuration,
`--split validation`, and episode count:

```sh
uv run python -m pystk2_project.training.evaluate \
  --config configs/ppo-all-tracks.toml \
  --model runs/all-lr2e4-seed42/best/best_model.zip \
  --split validation --episodes 10 \
  --output reports/all-lr2e4-seed42.json
```

`--episodes` means episodes **per track**: ten across 17 eligible tracks is 170 races.
Reports contain per-track results, track-balanced summary scores, checkpoint
hashes, and a benchmark-protocol fingerprint. Selection uses seed 10042,
validation uses 20042, and test uses 30042, with deterministic offsets per track.
These are held-out seeds, not held-out tracks: all machines train on all tracks.

Collect the reports on one machine and compare:

```sh
uv run python -m pystk2_project.training.compare reports/*.json \
  --output leaderboard.json
```

The comparator rejects reports with different benchmark settings, versions, or
source fingerprints. Rank uses equal track weighting: higher finish rate, then
lower mean position, then lower completed-race steps per unit of track length.
Per-track raw completion steps remain available. No finished races produces a
missing completion-speed metric, not a misleading zero. Scores are estimates;
inspect the per-track results and consistency across seeds before declaring one
learning rate better.

After selecting a winner on validation, evaluate it once with `--split test`
for a final report. Avoid using the test results to repeatedly pick winners.
Retrieve the winning model **and** its matching normalization companion, plus
its configuration and metadata. Policy/checkpoint files remain separate per run;
the comparison command reports a winner without overwriting any models.

### Watch a particular track

```sh
uv run python -m pystk2_project.training.evaluate \
  --config configs/ppo-all-tracks.toml \
  --model runs/all-lr2e4-seed42/best/best_model.zip \
  --track lighthouse --episodes 3 --render
```

Use this evaluator to preserve the configured vehicle. The upstream race CLI
still assigns its own vehicle. TensorBoard exposes `tracks/eval/<track>/...`,
`tracks/train/<track>/...`, and `eval/normalized_completion_steps` alongside
aggregate finish rate and position. Global episode reward/length can change
with track length, so compare those primarily within each track.

## PPTI sweep scripts

[remote_scripts/README.md](remote_scripts/README.md) documents the configured
12-machine sweep. All machines start from scratch on all tracks for 1,500,000
steps, with six seeds at each of two learning rates. After preparing the shared
remote environment, launch from your computer:

```sh
bash remote_scripts/launch_remote.sh --dry-run
bash remote_scripts/launch_remote.sh
```

Add training later, preserving earlier parts:

```sh
bash remote_scripts/continue_remote.sh 500000
```

The scripts use numbered parts, detached tmux sessions, per-job logs and duplicate
launch protection. They do not provision environments or copy source automatically.

### Position-dependent time-cost experiment

`configs/ppo-all-tracks-position-cost.toml` replaces the flat time cost with
0.05/0.10/0.15/0.20 per step in first/second/third/fourth place. It keeps all other
training settings and finish bonuses unchanged. Remote reward branches preserve
the original runs and share a frozen source checkpoint and normalization files:

```sh
bash remote_scripts/continue_remote.sh 500000 --branch control
# Once the control jobs finish:
bash remote_scripts/continue_remote.sh 500000 --branch position-cost
```

See [the branch workflow](remote_scripts/README.md#compare-a-position-dependent-reward-against-the-current-reward)
for stopping/syncing, selecting a common source step, later branch continuations,
and evaluating both reward variants with the same validation benchmark.

### Parallel reward ablation

`remote_scripts/launch_reward_sweep.sh` runs control, mild position cost, and
strong position cost on four matched seeds each (12 machines). Learning rate
is fixed at 0.0002, every run uses all tracks, and each seed's three variants
share one frozen original policy/statistics pair. Default budget is 500,000
additional steps. Original runs are preserved.

After stopping the old sweep and syncing the updated source/config/scripts:

```sh
bash remote_scripts/launch_reward_sweep.sh --dry-run
bash remote_scripts/launch_reward_sweep.sh
```

See [the reward-sweep workflow](remote_scripts/README.md)
for the stop/sync commands, source selection, later continuation, and common
validation benchmark.

## Select and export a policy from copied remote runs

Copy the remote run folders into `runs/`, keeping each checkpoint's matching
`.normalization.npz` file. Selectors do not infer missing statistics or use a
newer checkpoint's statistics for an older policy.

List the candidates without starting races:

```sh
uv run python scripts/select_best_policy.py --runs runs --list
```

Evaluate them on the same all-track validation benchmark and export the winner:

```sh
uv run python scripts/select_best_policy.py \
  --runs runs --episodes 3 --output dist/submission
```

This evaluates each run/part's saved best policy, final policy, and latest
periodic checkpoint, removing byte-identical policy/statistics duplicates.
Older periodic checkpoints are omitted by default to keep selection manageable;
add `--all-checkpoints` to evaluate every saved periodic policy as well.
The winner is the strongest **evaluated candidate**, not a guarantee of the best
policy on every future race. Original checkpoints are not edited.

Every candidate uses the same config (`configs/ppo-all-tracks.toml` by default),
validation seeds, tracks, opponents, and episode count. Each policy retains its
own frozen observation normalization and inference/recovery settings. Ranking
uses finish rate, then mean final position, then normalized completion steps;
training rewards from different reward variants are not compared. The selector
performs actual races rather than trusting incomparable historical reward logs.
Three episodes per track across 17 eligible tracks means 51 races per unique candidate,
so selection can take a while. `--episodes 1` is faster but gives a noisier ranking.
`--track lighthouse` is available for a small diagnostic run; omit it when
selecting an all-track submission.

The script saves these outside the upload directory:

```text
reports/policy-selection/
    leaderboard.json              # Ranked successful candidates and failures
    winner.json                   # Original paths, winning snapshot, and scores
    benchmark-<signature>.toml    # Common evaluation configuration
    candidates/<id>/
        model.zip
        model.normalization.npz
        evaluation-<signature>.json
        evaluation-<signature>.log
```

Candidate snapshots are stable local copies. Valid cached evaluation reports
are reused when rerunning with the same benchmark settings and code. Interrupted
selection can therefore resume with the same command if no export was created.
Corrupt/incompatible policies are recorded as failures; selection continues.
Each candidate has a 900-second timeout by default (`--timeout` overrides it),
and its evaluator/worker process group is terminated on timeout or interruption.
The printed log path shows per-track progress while a candidate is running.

`dist/submission/` contains only the winner's flat inference files, weights and
normalization statistics. It is never overwritten; choose another `--output`
if a previous export already exists. The script does **not** upload or deploy.
Check the selected export using the platform-pinned runtime before submitting:

```sh
uv run scripts/check_submission.py dist/submission
```

The local selector uses the project's environment version; this check separately
verifies compatibility with the submission runtime. To watch the selected policy
through the training-style environment, use the `snapshot` and `benchmark_config`
paths recorded in `winner.json` with `training.evaluate --render`.

## Continuous throttle and steering baseline

`configs/ppo-continuous-all-tracks.toml` is a separate, from-scratch experiment:

- Every track, with balanced episode sampling.
- One learning kart and three built-in AIs, difficulty 2, pinned `tux` vehicle.
- Two **continuous** policy outputs; no acceleration or steering discretization.
- Brake, drift, fire and nitro held off. Rescue is automatic only through the
  existing stall detector/cooldown; it is not learned.
- Continuous-observation normalization, the flat-cost racing reward, and the
  existing 64×64 actor/critic baseline. Older configurations remain unchanged.

The policy action is a two-element Box in `[-1, 1]`: throttle is mapped smoothly
to physical acceleration `[0, 1]`, and steering maps to `[-1, 1]`. The underlying
`flattened-v0` environment retains the buttons so gated recovery can pulse rescue;
all other buttons stay zero. `action_mode = "continuous"` is recorded in each
checkpoint and used by evaluation/export. The older `driving_only = true` option
without this mode still uses discretized acceleration/steering.

Start a local 50,000-step trial:

```sh
uv run pystk2-train --config configs/ppo-continuous-all-tracks.toml \
  --timesteps 50000 --run-dir runs/ppo-continuous-local
```

This is an early learning/pipeline trial, not an expectation of competitive
performance across all 17 eligible tracks. PPO rounds the budget to rollout batches.
Evaluation runs every 50,000 steps, with one episode per track in this config;
checkpoints are saved every 25,000 steps.

Watch training in another terminal:

```sh
uv run tensorboard --logdir runs
```

After the trial finishes, watch it in the same environment as training:

```sh
uv run python -m pystk2_project.training.evaluate \
  --config configs/ppo-continuous-all-tracks.toml \
  --model runs/ppo-continuous-local/final_model.zip \
  --track lighthouse --episodes 3 --render
```

Use another track name to inspect other tracks. Resume this continuous policy
for a longer run with the same config and a new output directory:

```sh
uv run pystk2-train --config configs/ppo-continuous-all-tracks.toml \
  --resume runs/ppo-continuous-local/final_model.zip \
  --timesteps 1000000 --run-dir runs/ppo-continuous-long
```

Export, policy selection, and normalization companions work as before. Direct
resume from an older MultiDiscrete checkpoint is rejected because the action
space and policy distribution changed. For a later remote deployment, use the
generic remote launcher with this config and a new experiment name, initially
without a bootstrap checkpoint. The existing reward-ablation scripts and jobs
are left unchanged.

### Remote continuous-control reward comparison

`launch_continuous_sweep.sh` starts 12 fresh continuous-control policies: original
environment reward, flat-cost control, and position-dependent time cost, each
with seeds 1–4 at learning rate 0.0002. All run on every track. Default budget is
1,500,000 steps per run; no old discrete checkpoints are reused.

After stopping previous jobs and syncing the updated source/config/scripts:

```sh
bash remote_scripts/launch_continuous_sweep.sh --dry-run
bash remote_scripts/launch_continuous_sweep.sh
```

Use `close_continuous_sweep.sh` to stop this sweep, or
`launch_continuous_sweep.sh --continue --timesteps 3000000` to add training later.
See [remote_scripts/README.md](remote_scripts/README.md) for machine/reward mapping,
stop/sync commands and common validation settings.

### Mandatory track exclusions

Training, checkpoint evaluation, standalone evaluation and policy selection
exclude `minigolf`, `mines`, `stk_enterprise` and `xr591`. `tracks = "all"` now
means all eligible tracks (17 in the installed 21-track catalogue). Explicit
lists are filtered too, and explicitly selecting an excluded track fails if
no eligible tracks remain. The same shared resolver is used in training and
evaluation; there is no configuration override that re-enables excluded tracks.

Sync the updated `src/` to the remote project before starting the next sweep.
Existing running Python processes and historical reports are not rewritten; new
processes use the exclusions. Benchmark signatures change, so old 21-track
selection reports are not reused as new 17-track results.
