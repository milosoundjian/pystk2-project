# Local training

Run commands from the repository root after `uv sync --locked`.

## SAC baseline

```sh
uv run pystk2-train --config configs/sac/all-tracks.toml \
  --run-dir runs/sac-safeguards-500k
# Equivalent SAC-specific entry point:
# uv run python -m pystk2_project.training.sac --run-dir runs/sac-safeguards-500k
```

The default config uses 500k online steps, one race worker, three difficulty-2
AI opponents, the `tux` kart, all eligible tracks and one lap. Every worker
samples tracks in shuffled cycles. Track coverage is recorded in TensorBoard
and `train_tracks.json` / `eval_tracks.json`. The four excluded competition
tracks are filtered from automatic and explicit track lists.

The normalized policy action is `[throttle, steering, drift, nitro]` in
`[-1, 1]`. Throttle maps to `[0, 1]`; steering passes through; drift and nitro
activate through the configured safeguards below. Brake/items stay off.
The same safeguard logic runs in training, evaluation and exported inference.
The thresholded buttons are a continuous-action approximation, not a hybrid
continuous/discrete SAC policy.

One action lasts 0.1 seconds (**10 Hz**), matching the intended submission
control interval. Keep this setting identical in training, evaluation and the
target race runtime.

## Observation/action history

`training.history_steps = 3` supplies:

```text
o_t, (o_{t-1}, a_{t-1}), (o_{t-2}, a_{t-2}), (o_{t-3}, a_{t-3})
```

History is newest first. The current action is not part of its own input.
Missing observations repeat the initial observation; missing actions are zero.
No history crosses race boundaries. Past observations are copied before native
simulator storage can change. Past actions contain normalized throttle/steering
and binary drift/nitro commands after thresholding. These are button commands,
not confirmation that a physical drift or nitro boost occurred.

The Dict observation has stacked `continuous` and `discrete` fields plus
`history_actions` (12 values). With the installed environment the default pruned input has 572 encoded features:
352 continuous values, 204 one-hot categorical values, 12 action-history values
and four safeguard-state values.
VecNormalize scales only continuous observations; action history,
one-hot categories, safeguard state and rewards are not normalized. Matching normalization
statistics accompany every saved model. The same history wrapper runs through
the platform agent's observation/action adapter.

## Policy observation filtering

`training.exclude_observation_fields` removes `powerup_type`, `powerup_count`,
`aux_ticks` and `front` from the default SAC network input. Filtering runs after
safeguards and before history stacking, so all four sensor frames use the same
reduced layout while recovery and nitro gating still read the complete sensors.
Track geometry, progress, velocity, opponents, pickups/hazards and drift feedback
remain available. The filter does not reduce opponent slots or alter rewards.

The filter is saved in each model's settings and reconstructed for evaluation
and export. Old checkpoints retain their original unfiltered inputs. Starting
or resuming with a different field selection is rejected: use a fresh policy
and run directory for this input change. Remote workers validate the same
compatibility rule before continuation.

## Driving safeguards

The default SAC config enables `[training.safeguards]` and disables the older
`[training.recovery]` gate so recovery is applied once.

- **Drift hysteresis:** enter drift above `+0.2`, release below `-0.2`, otherwise
  retain the previous command. There is no forced minimum hold duration.
- **Nitro availability:** allow the requested boost only while observed energy
  is greater than zero. Steering and acceleration are unchanged.
- **Recovery:** after the countdown, rescue when speed stays below 1 m/s and
  forward progress stays below 1 m for 50 steps (5 seconds). Reaching the
  progress threshold or moving faster resets the stalled counter. A rescue
  pulses for one action and starts a 150-step (15-second) cooldown.

The current `safeguards` observation contains drift-command state, stalled-time
fraction, cooldown fraction and progress since the stall anchor (metres). It is
not stacked or normalized. Action history records drift/nitro **after these
rules**, including a latched drift through the deadband and blocked empty-energy
nitro. The learner's replay actions remain the policy's proposals, as required
for learning the stateful wrapped environment.

Changing this observation layout requires a **fresh policy**, not resuming a
checkpoint trained without safeguards. Existing model exports and evaluation
retain their saved wrapper settings. Use a new run directory, for example:

```sh
uv run pystk2-train --config configs/sac/all-tracks.toml \
  --run-dir runs/sac-safeguards-500k
```

For a new remote sweep, keep existing runs separate with a new name:

```sh
PYSTK_EXPERIMENT_NAME=sac-safeguards-v1 bash remote_scripts/launch_sac_remote.sh
```

Use that same environment override with stop/continue scripts for this sweep.
Continuation rejects incompatible safeguard settings. Do not layer the older
recovery gate on top of safeguards.

## Hyperparameters and reward

SAC defaults: two 256-unit hidden layers, two critics, batch size 256, automatic
entropy tuning, 10k random-exploration steps, and one gradient update per vector
environment step. The replay capacity is 200k transitions; the history-backed
replay allocation is roughly 0.75 GB.

The current SAC reward is exactly **-1 per step**, including the finishing
step, with zero progress, placement or finish bonuses. Gamma is `0.999`,
roughly a 100-second discounted horizon at 10 Hz. The episode limit is 3000
steps (300 simulated seconds) for both training and evaluation. Logged episode
return is therefore negative episode length; SAC still optimizes its discounted,
entropy-regularized objective. Timeouts remain truncations and bootstrap rather
than masquerading as successful finishes. Configuration tables separate `[run]`, `[environment]`, `[training]`,
`[sac]`, `[reward]` and `[evaluation]`. The config includes a single PyTorch CPU
thread to avoid overhead for small networks. A 500k budget is an experiment,
not a guarantee of winning against the AI.

Useful overrides:

```sh
uv run pystk2-train --config configs/sac/all-tracks.toml \
  --run-dir runs/sac-lighthouse-test --track lighthouse --timesteps 20000

uv run pystk2-train --config configs/sac/all-tracks.toml \
  --run-dir runs/sac-seed2 --seed 2 --learning-rate 0.0003
```

`--track` restricts both training and evaluation. Always choose a new run directory.

## Logs and outputs

```sh
uv run tensorboard --logdir runs/sac-safeguards-500k/tensorboard
```

SAC collects 10k warmup steps before gradient updates. The first evaluation
starts at 25k online steps, then repeats every 25k. Each evaluation races all
configured tracks before aggregate `eval/*` metrics appear. This can take time.
Training race metrics include final position, completion, speed and control use;
per-track metrics appear under `tracks/*` and coverage under `coverage/*`.

```text
runs/<experiment>/
  config.toml                 # Original input config
  config.json                 # Effective settings after CLI overrides
  metadata.json               # Versions, source fingerprint and resume source
  train_tracks.json
  eval_tracks.json
  tensorboard/SAC_*/
  checkpoints/sac_<N>_steps.zip
  checkpoints/sac_<N>_steps.normalization.npz
  best/best_model.zip
  best/best_model.normalization.npz
  best/selection.json
  evaluations/                # Per-evaluation benchmarks and aggregate history
  final_model.zip
  final_model.normalization.npz
```

Selection prioritizes finish rate, mean final position and normalized completion
length. Keep a model and its own normalization file together. Do not mix
statistics from a later checkpoint with an older policy.

## Warm start for the time-cost objective

Starting with a policy that already finishes can help a constant time-cost
reward discover successful trajectories. The best compatible safeguarded policy
in the existing local runs is the 50k-step checkpoint from
`runs/sac-safeguards-500k/best/best_model.zip` (10/17 finishes under its original
1500-step evaluation). The earlier higher-finishing history-only policy has a
different observation/wrapper layout and cannot be transferred directly.

```sh
uv run pystk2-train --config configs/sac/all-tracks.toml \
  --warm-start runs/sac-safeguards-500k/best/best_model.zip \
  --run-dir runs/sac-time-cost-500k
```

This copies the actor and paired observation-normalization statistics. Critics,
target critics, optimizers, replay and entropy temperature start fresh for the
new reward/gamma. It evaluates the starting actor at step zero. Unlike ordinary
fresh training, it uses the transferred stochastic actor immediately, with no
random-action warmup. The actor is held fixed for the first 5000 transitions
while critics/temperature learn; then actor updates are enabled. Configure this
with `run.warm_start_actor_freeze_steps`. TensorBoard starts at zero because this
is a new optimization run, not full checkpoint continuation.

The 3000-step limit allows slow/long-track finishes, but failed races take twice
as long as with a 1500-step limit. It does not replace a competent starting policy.
A higher gamma also makes critic learning more demanding; this is an experiment,
not a guaranteed fix for SAC instability. Compare candidates under the same
race timeout and keep a separate benchmark at the target competition limit.

`--warm-start` is SAC-only and cannot be combined with `--resume` or an old replay
buffer. Saved observation/action/history/safeguard settings and actor weights
must be compatible with the new model. No checkpoint is modified in place.

## Continue training

```sh
uv run pystk2-train --config configs/sac/all-tracks.toml \
  --resume runs/sac-safeguards-500k/final_model.zip \
  --run-dir runs/sac-history-continued --timesteps 500000
```

The budget is additional steps and TensorBoard timestep numbering continues.
Model checkpoints retain policy, critics, optimizers and normalization. Without
replay, SAC fills a fresh warmup buffer before further updates.

To retain replay at normal completion, set `run.save_replay_buffer = true`
**before the source run**. Then add this to continuation:

```sh
--replay-buffer runs/sac-safeguards-500k/replay_buffer.pkl
```

Replay files can be large. Periodic model checkpoints do not include replay;
restoring replay requires matching spaces and worker count. Resume also checks
algorithm, action mode, history length and policy architecture.

## Fresh PPO with the original environment reward

Use the current four-control MLP, three history pairs, pruned observations and
safeguards with the environment's reward passed through unchanged:

```sh
uv run pystk2-train --config configs/ppo/racing-original-reward.toml \
  --run-dir runs/ppo-original-reward-500k
```

This starts from random weights and fresh normalization. The 500k budget, gamma
0.999, 3000-step timeout, 10-Hz control interval and PPO settings are retained
from the time-cost experiment. Only the reward configuration changes:
`[reward] enabled = false` bypasses `RacingReward`, with no reward normalization.
The original reward is used for both training and evaluation. Use this same
config with `training.evaluate` to preview or benchmark the resulting policy.

## Fresh PPO with the time-cost objective

To compare PPO against SAC with the current four-control/history/safeguard setup:

```sh
uv run pystk2-train --config configs/ppo/racing-time-cost.toml \
  --run-dir runs/ppo-time-cost-500k
```

This starts a random PPO policy with fresh normalization; no source checkpoint
is used. The reward remains -1 per step, gamma is 0.999, the timeout is 3000 steps,
and the budget is 500k steps. Track sampling, opponents, pruned observations,
history and safeguards match the current SAC setup.

PPO uses learning rate 0.0001, 2048-step rollouts, batch size 256, ten optimization
epochs, GAE lambda 0.99, clipping 0.2, entropy coefficient 0.001 and target KL 0.03,
with two 256-unit hidden layers. SB3 completes full rollouts, so the final step
count can slightly exceed the requested budget. Checkpoints, TensorBoard,
selection and export use the same shared workflow as the earlier PPO runs.

```sh
uv run tensorboard --logdir runs/ppo-time-cost-500k/tensorboard

uv run python -m pystk2_project.training.evaluate \
  --config configs/ppo/racing-time-cost.toml \
  --model runs/ppo-time-cost-500k/best/best_model.zip \
  --track lighthouse --episodes 1 --render
```

## Extend PPO in the same TensorBoard curve

After the original run finishes and saves its final checkpoint, append one
million additional steps to its existing TensorBoard run:

```sh
uv run pystk2-train --config configs/ppo/racing-original-reward.toml \
  --resume runs/ppo-original-reward-500k/final_model.zip \
  --run-dir runs/ppo-original-reward-continued-1m \
  --timesteps 1000000 \
  --tensorboard-run runs/ppo-original-reward-500k/tensorboard/PPO_1
```

The new output directory keeps continuation checkpoints/configs/evaluations
separate. TensorBoard appends a new event file inside the existing `PPO_1`
directory without changing old files. Policy/optimizer state and matching
normalization are restored; timestep numbering continues from the final model
(roughly 500k to 1.5m, with PPO rollout rounding). Keep monitoring the original
TensorBoard directory. The explicit `--tensorboard-run` argument requires
`--resume` and must identify the exact folder containing event files, not its
parent. Rewinding to a best/older checkpoint below the last logged step is
rejected; use separate logs for that branch. Wait for the previous writer to
finish before appending to the same run. Keep the reward/race settings unchanged
for a comparable continuous curve.

## PPO baselines

PPO uses the same trainer, race metrics, normalization, evaluation and export:

```sh
uv run pystk2-train --config configs/ppo/lighthouse.toml \
  --run-dir runs/ppo-lighthouse

uv run pystk2-train --config configs/ppo/all-tracks.toml \
  --run-dir runs/ppo-all-tracks
```

`pystk2-train` without `--config` retains the Lighthouse PPO default. PPO's
multi-discrete and two-control continuous variants remain in `configs/ppo/`;
the SAC config selects its own four-control/history setup. See
[PPO experiments](ppo-experiments.md) for the earlier driving and reward variants.
