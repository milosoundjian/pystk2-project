# PPO experiment reference

Earlier driving-baseline and competitive-racing workflows. For the current SAC
workflow, see [training](training.md). Commands run from the repository root.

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
uv run pystk2-train --config configs/ppo/lighthouse.toml \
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

