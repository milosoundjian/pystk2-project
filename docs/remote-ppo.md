# PPO remote experiment reference

These scripts start one independent all-track PPO run on each configured PPTI
machine. They use SSH and detached tmux sessions; closing your local terminal
does not stop the jobs. They do not synchronize weights between machines.
For the current SAC sweep, see [remote training](remote-training.md).

The sweep template is defined in `configs/ppo.sh` (only uncommented machines,
seeds and learning rates are launched):

- Shared project: `/Vrac/21500050/pystk2-project`.
- Machines `ppti-14-302-01` through `ppti-14-302-12`.
- Six seeds (1–6) at learning rate `0.0001`, and the same seeds at `0.0002`.
- All tracks on every machine, using `configs/ppo/all-tracks.toml`.
- **Start from scratch**, for **1,500,000 steps** per job.
- One training race worker per job, plus its evaluation worker.

## Prepare the shared project once

From the local repository root, copy source and configuration to the shared
remote directory. No models are needed for this fresh-start sweep:

```sh
ssh ppti-14-302-01 'mkdir -p /Vrac/21500050/pystk2-project'
rsync -av src configs remote_scripts tests pyproject.toml uv.lock \
  .python-version README.md \
  ppti-14-302-01:/Vrac/21500050/pystk2-project/
```

On a PPTI machine, prepare the environment:

```sh
cd /Vrac/21500050/pystk2-project
uv sync --locked
```

tmux must also be installed. The project directory and environment are assumed
to be shared across these machines. If they are not shared, copy and prepare
the project on each machine. Do not copy the local macOS `.venv` to Linux.

Workers directly use the prepared `.venv/bin/python`; they do not run concurrent
`uv sync` commands against a shared environment. If using a preinstalled Python
environment instead, set `remote_python` to its absolute Python path in
`configs/ppo.sh` (or set `PYSTK_REMOTE_PYTHON` locally). That environment must
contain this package and its dependencies. The worker validates the configuration
and any resume checkpoint before launching training.

## Launch the initial 1.5 million steps

From your local repository:

```sh
bash remote_scripts/launch_remote.sh --dry-run
bash remote_scripts/launch_remote.sh
```

The dry run prints commands without making SSH connections. The real launcher
uses noninteractive SSH authentication and reports failures per machine; it
continues trying other machines and exits nonzero if any launch failed.

Each job writes a separate directory, for example:

```text
runs/all-tracks-v1-lr0p0001-seed1/
    part-1/
        config.json
        metadata.json
        tensorboard/
        checkpoints/
        best/
        final_model.zip
        final_model.normalization.npz
runs/remote_logs/
    all-tracks-v1-lr0p0001-seed1-part1.log
    all-tracks-v1-lr0p0001-seed1-part1.exit
```

The tmux session for this example is `all-tracks-v1-lr0p0001-seed1-part1`.
The `.exit` file is written when the job ends: `0` means success. Abrupt machine
shutdown or forced termination may prevent it from being written. The launcher
prints every session name and log path. Output is unbuffered and shown in both
the attached tmux pane and the log. Fresh jobs start PPO updates immediately;
resumed jobs first evaluate their starting policy. Setup and evaluation messages
show activity even before a rollout summary appears. The all-track config uses
one PyTorch CPU thread for the small policy network.

On the corresponding remote machine:

```sh
tmux attach -t all-tracks-v1-lr0p0001-seed1-part1
# Or just inspect the log:
tail -f runs/remote_logs/all-tracks-v1-lr0p0001-seed1-part1.log
```

Repeated initial launches do not overwrite existing jobs or logs. Change
`experiment_name` for a new independent sweep. Keep it unchanged to continue
this sweep. The launcher does not automatically copy local source changes;
finish/stop active jobs before updating code in the shared project.

## Train additional steps

After the initial jobs finish:

```sh
bash remote_scripts/continue_remote.sh 500000 --dry-run
bash remote_scripts/continue_remote.sh 500000
```

This adds 500,000 steps to each job, starting from that job's own latest policy.
It creates `part-2/`, then `part-3/` on another continuation, preserving all prior
parts. The existing weights, optimizer state and normalization statistics are
restored. Step counters in TensorBoard continue from the resumed checkpoint.

The worker selects the highest numbered existing part, then:

1. Uses its `final_model.zip` if present.
2. Otherwise uses its highest-step periodic checkpoint (for interrupted jobs).
3. Fails if neither exists, rather than silently starting from scratch.

Normalization companions must remain beside the chosen checkpoint. It refuses
to continue a job while any tmux session for that job is still running. Jobs on
other machines are independent, so a failed continuation does not prevent other
machines from being attempted. If some initial jobs never launched, rerun the
initial launcher: it skips by refusing existing jobs and attempts the missing ones.

Recovery resumes from the last saved checkpoint, not an exact in-progress race.
PPO rounds budgets to rollout batches. Changing `learning_rates`, `seeds` or
`experiment_name` changes job identities; keep these unchanged when continuing.
Edits to other training settings take effect through the configuration and are
captured in the new part's effective `config.json`.

To continue one specific job directly on its machine:

```sh
bash remote_scripts/run_experiment.sh 1 0.0001 --continue --timesteps 500000
```

An optional `--resume PATH` starts a new part-1 job from a chosen checkpoint
instead of scratch. The standard initial launcher leaves it unset. In config,
`bootstrap_checkpoint` is empty for fresh starts; continuations discover their
own checkpoints and do not use that initial setting.

## Stop the sweep

```sh
bash remote_scripts/close_remote.sh --dry-run
bash remote_scripts/close_remote.sh
```

This sends Ctrl-C to this sweep's tmux jobs. It does not kill unrelated sessions.
Periodic checkpoints remain available; interruption does not guarantee a final
model will be saved. `continue_remote.sh` can resume the latest periodic save.

## Observe and compare

Run TensorBoard on the shared machine:

```sh
uv run tensorboard --logdir runs --host 127.0.0.1
```

From your computer, forward its port and open http://localhost:6006:

```sh
ssh -N -L 6006:127.0.0.1:6006 ppti-14-302-01
```

Each part has its own TensorBoard run. Evaluate candidates with the same
all-track validation configuration before selecting a winner:

```sh
uv run python -m pystk2_project.training.evaluate \
  --config configs/ppo/all-tracks.toml \
  --model runs/all-tracks-v1-lr0p0001-seed1/part-1/best/best_model.zip \
  --split validation --episodes 10 \
  --output reports/lr1e4-seed1-part1.json
```

Repeat for other candidates, including the best from earlier parts if a
continuation regresses. Then compare the reports:

```sh
uv run python -m pystk2_project.training.compare reports/*.json
```

Retrieve the winning checkpoint with its matching `.normalization.npz`,
configuration and metadata. No weight averaging is performed.

## Compare a position-dependent reward against the current reward

The existing `configs/ppo/all-tracks.toml` remains the control. The new
`configs/ppo/all-tracks-position-cost.toml` changes only the time cost:
`[0.05, 0.10, 0.15, 0.20]` for first through fourth place, replacing the flat
`0.1`. Progress reward, finish bonuses, learning rates, seeds and all-track
coverage remain unchanged. Every step still costs reward.

The new branch commands freeze each source policy and its matching normalization
statistics under `runs/<source-job>/branch-points/position-cost-v1/`. Both reward
branches reuse these exact files, verified by checksums. Original run files are
preserved. These scripts do not stop active sources automatically.

### Stop, sync, then branch

When ready, stop the original jobs with your current local stop script:

```sh
bash remote_scripts/close_remote.sh
```

Wait for the original tmux sessions to exit. Then copy the updated implementation:

```sh
rsync -av src configs remote_scripts \
  ppti-14-302-01:/Vrac/21500050/pystk2-project/
```

Keep the original `experiment_name` in `configs/ppo.sh` (or use the same
`PYSTK_EXPERIMENT_NAME` override) so the commands find the existing source jobs.
No environment/dependency update is required for this reward change.

For an unchanged-reward control continuation:

```sh
bash remote_scripts/continue_remote.sh 500000 --branch control --dry-run
bash remote_scripts/continue_remote.sh 500000 --branch control
```

After the control jobs finish, run the new-reward continuation:

```sh
bash remote_scripts/continue_remote.sh 500000 --branch position-cost --dry-run
bash remote_scripts/continue_remote.sh 500000 --branch position-cost
```

You may run the position-cost branch first instead. Both start from the same
frozen source, not from one another. Only run one branch at a time on each
machine; the script checks for active source/sibling jobs before creating a
branch. Outputs are separate:

```text
runs/<original-job>/part-1/                       # Preserved original
runs/<original-job>/branch-points/position-cost-v1/
    model.zip
    model.normalization.npz
    manifest.json                               # Source path, steps, hashes
runs/<original-job>-control/part-1/              # Flat-cost continuation
runs/<original-job>-position-cost/part-1/        # New-cost continuation
```

By default, the first branch freezes the latest source part's final model, or
its latest periodic checkpoint after interruption. To give every seed the same
starting step budget, add `--checkpoint-steps N` to both branch commands, using
an exact periodic checkpoint that exists on **every** machine. For example,
`--checkpoint-steps 750000` requires `ppo_750000_steps.zip` and its statistics.
There is no silent fallback to another step. A frozen point cannot be changed;
use `--branch-point ANOTHER_NAME` for a new snapshot experiment, together with a
new output identity if the destination branch already exists.

To add more steps to an already-created reward branch:

```sh
bash remote_scripts/continue_remote.sh 500000 \
  --branch position-cost --existing-branch
```

This resumes that branch's latest part rather than returning to the frozen
original. Omitting `--existing-branch` deliberately refuses to overwrite an
already-created branch. The unqualified `continue_remote.sh 500000` still
continues the original sweep with its original reward.

### Use the same evaluation reward for both branches

Training returns differ by construction, so do not compare their reward curves
as if they were the same score. Compare completion, placement and normalized
completion time. For external validation, evaluate **both** using the same
control benchmark config (`configs/ppo/all-tracks.toml`), regardless of their
training reward:

```sh
uv run python -m pystk2_project.training.evaluate \
  --config configs/ppo/all-tracks.toml \
  --model runs/all-tracks-v1-lr0p0001-seed1-position-cost/part-1/best/best_model.zip \
  --split validation --episodes 10 \
  --output reports/lr1e4-seed1-position-cost.json
```

Repeat with the `-control/` path and another report name. The comparator can then
rank them using an identical benchmark protocol. If you evaluate each with its
own reward config, the protocol fingerprints differ and comparison is rejected.
`race/mean_time_cost` shows the average charged cost during training. Inference
and model export need no reward wrapper; normalization and recovery settings
remain paired with each policy as before.

## Twelve-machine reward ablation: three rewards × four matched seeds

`configs/ppo-rewards.sh` defines a separate sweep without changing the original
`configs/ppo.sh` or its stop commands:

| Machines | Reward | Training seeds | Learning rate |
| --- | --- | --- | --- |
| 01–04 | Control: flat 0.10 time cost | 1–4 | 0.0002 |
| 05–08 | Mild: 0.075 / 0.10 / 0.125 / 0.15 | 1–4 | 0.0002 |
| 09–12 | Strong: 0.05 / 0.10 / 0.15 / 0.20 | 1–4 | 0.0002 |

All jobs train on all tracks, with 500,000 **additional** steps. Progress reward,
finish bonuses, recovery, PPO settings, and evaluation stay the same. A seed's
three variants all resume the same original `0.0002` policy for that seed;
they do not start from the policy previously trained on their destination host.
This preserves four matched replicates while keeping learning rate fixed.

### Stop the original sweep, update, and launch the reward sweep

From the local repository, stop the currently configured original jobs:

```sh
bash remote_scripts/close_remote.sh
```

Wait for their tmux sessions to exit before updating shared source files:

```sh
rsync -av src configs remote_scripts \
  ppti-14-302-01:/Vrac/21500050/pystk2-project/

bash remote_scripts/launch_reward_sweep.sh --dry-run
bash remote_scripts/launch_reward_sweep.sh
```

No dependency/environment change is required. The initial reward-sweep launcher
checks every original host for active source/reward sessions and aborts if a host
is unreachable or any matching job is running. It then freezes and validates all
four source checkpoint/statistics pairs before launching any training jobs.
Files are shared through the configured NFS project directory.

Defaults assume the original sweep is named `all-tracks-v1`, with source jobs
such as `all-tracks-v1-lr0p0002-seed1`. If you used a different original experiment
name, use the matching name for stopping and source discovery:

```sh
PYSTK_EXPERIMENT_NAME=YOUR_ORIGINAL_NAME bash remote_scripts/close_remote.sh
PYSTK_SOURCE_EXPERIMENT_NAME=YOUR_ORIGINAL_NAME \
  bash remote_scripts/launch_reward_sweep.sh
```

By default, the launcher freezes the latest available original checkpoint per
seed under the separate branch point `reward-ablation-v1`. Those four starting
points can differ in training step count, but all three rewards for a given seed
share exactly the same files. To use one common starting step across all four
seeds, specify an existing periodic checkpoint on every source:

```sh
bash remote_scripts/launch_reward_sweep.sh --checkpoint-steps 750000
```

There is no silent fallback to a different step. Frozen branch points cannot be
changed: choose another `PYSTK_REWARD_BRANCH_POINT` and a new
`PYSTK_REWARD_EXPERIMENT_NAME` for a different source experiment. The launcher
uses the original policies by default, not earlier position-cost continuations.
`source_run_suffix` is available in `configs/ppo-rewards.sh` for an explicit
alternative, but should stay empty for this ablation.

Outputs are separated by variant and seed, for example:

```text
runs/reward-ablation-v1-control-lr0p0002-seed1/part-1/
runs/reward-ablation-v1-mild-lr0p0002-seed1/part-1/
runs/reward-ablation-v1-strong-lr0p0002-seed1/part-1/
```

Use these scripts for later reward-sweep operations:

```sh
# Stop only the new reward-sweep jobs:
bash remote_scripts/close_reward_sweep.sh

# After they finish/stop, continue each variant from its own latest policy:
bash remote_scripts/launch_reward_sweep.sh --continue --timesteps 500000
```

The original `close_remote.sh` and `continue_remote.sh` still address the old
learning-rate/seed sweep. Use the new reward-specific scripts for the new jobs.

### Compare outcomes

Evaluate all candidates with **the same** `configs/ppo/all-tracks.toml` validation
benchmark, not their different training-reward files. For example:

```sh
uv run python -m pystk2_project.training.evaluate \
  --config configs/ppo/all-tracks.toml \
  --model runs/reward-ablation-v1-mild-lr0p0002-seed1/part-1/best/best_model.zip \
  --split validation --episodes 10 \
  --output reports/mild-seed1.json
```

Repeat for all 12 candidates, then use `training.compare` as above. Inspect the
paired seed results and per-track finish/position/speed metrics; do not select a
reward solely because its training-return scale is larger. Neither the old runs
nor their checkpoint files are overwritten, and no policy weights are averaged.

## Continuous-control sweep: original, control and position-dependent rewards

Use `configs/ppo-continuous.sh` and `launch_continuous_sweep.sh` for the new
continuous throttle/steering experiment. This is separate from the previous
MultiDiscrete reward ablation; its configs and output directories are preserved.

| Machines | Reward | Config |
| --- | --- | --- |
| 01–04 | Original built-in environment reward | `continuous-all-tracks-original.toml` |
| 05–08 | Control: progress + flat time cost + terminal bonuses | `continuous-all-tracks.toml` |
| 09–12 | Position-dependent time cost | `continuous-all-tracks-position-cost.toml` |

Every group uses seeds **1–4**, learning rate **0.0002**, all tracks, four karts,
continuous acceleration/steering, observation normalization and gated automatic
recovery. Brake, drift, item use and nitro are off. All initial policies start
**from scratch**, with the same initialization seed matched across rewards.
No old discrete checkpoint or configured bootstrap is loaded. Default training
budget is **1,500,000 steps per run**, configurable in the sweep file or CLI.

The reward definitions are:

- **Original:** `[reward] enabled = false`; use the environment's own reward,
  including its per-step position bonus. No custom racing-reward wrapper.
- **Control:** `0.1 × progress - 0.1` each step, plus
  `100 + 50 × (4 - position)` on finishing.
- **Position:** the same progress and finish terms, replacing flat `0.1` with
  `0.05 / 0.10 / 0.15 / 0.20` in first/second/third/fourth place.

### Launch

If previous jobs are still using these machines, stop the appropriate old sweep:

```sh
bash remote_scripts/close_remote.sh        # Original learning-rate/seed sweep
bash remote_scripts/close_reward_sweep.sh  # Previous discrete reward sweep
```

Wait for sessions to exit before updating shared source files, then sync and
launch from your local repository:

```sh
rsync -av src configs remote_scripts \
  ppti-14-302-01:/Vrac/21500050/pystk2-project/

bash remote_scripts/launch_continuous_sweep.sh --dry-run
bash remote_scripts/launch_continuous_sweep.sh
```

The launcher checks the original sweep, previous reward sweep and continuous
sweep prefixes across all hosts before starting anything. Update the experiment
names/overrides if your previous sweeps used non-default names. No frozen source
checkpoints are needed for fresh starts, and `--checkpoint-steps` is rejected.
To start with three million steps instead of the default 1.5 million:

```sh
bash remote_scripts/launch_continuous_sweep.sh --timesteps 3000000
```

Example output paths:

```text
runs/continuous-rewards-v1-original-lr0p0002-seed1/part-1/
runs/continuous-rewards-v1-control-lr0p0002-seed1/part-1/
runs/continuous-rewards-v1-position-lr0p0002-seed1/part-1/
```

Set `PYSTK_CONTINUOUS_EXPERIMENT_NAME` for a new independent continuous sweep.
Existing output directories are never overwritten. The shared remote Python
and machine list still come from `configs/ppo.sh`.

### Stop or continue this sweep

```sh
bash remote_scripts/close_continuous_sweep.sh

# After jobs have finished/stopped, add another three million steps per run:
bash remote_scripts/launch_continuous_sweep.sh --continue --timesteps 3000000
```

Continuations resume each policy's own latest final/periodic checkpoint, restore
its normalization, keep its reward variant, and create the next numbered part.
Old sweep scripts continue to address their old jobs; use the continuous-specific
wrappers for this new sweep.

Evaluate all three groups with **one common validation reward/config**, e.g.
`configs/ppo/continuous-all-tracks.toml`, using the same seeds and episode count.
Compare finish rate, position and normalized completion steps, not the differing
training-return scales. The existing policy selector/exporter also supports
these continuous checkpoints.

### Excluded competition tracks

All training and evaluation now exclude `minigolf`, `mines`, `stk_enterprise`
and `xr591`, including when configs use `tracks = "all"` or explicit lists.
The current installed catalogue therefore resolves to 17 eligible tracks.
This applies to both continuous and older discrete sweep launchers through the
shared Python track resolver. Sync `src/` before launching new jobs. Existing
processes keep their loaded code until restarted.

