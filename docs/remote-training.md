# Report runs with Stable-Baselines3

Run commands from the repository root. Each machine trains one fresh policy
with one worker, a 500,000-step target and learning rate 0.0001. PPO finishes
its last 2,048-step rollout. Both methods use seeds 1–5, the same fixed
evaluation seeds, all eligible tracks, 10 Hz controls and the original environment reward.

| Algorithm | Hosts on ppti-14-302 | Machine settings | Training config |
| --- | --- | --- | --- |
| PPO | 06, 07, 09–11 | `remote_scripts/configs/report-ppo.sh` | `configs/ppo/racing-original-reward.toml` |
| SAC | 12–16 | `remote_scripts/configs/sac.sh` | `configs/sac/racing-original-reward.toml` |

Keep ten distinct hosts. The combined launcher ignores legacy experiment name
overrides. Change both experiment names in the shell configs for a new batch.

## Copy and prepare once

Prepare the shared directory if it does not exist:

```sh
ssh ppti-14-302-13 'mkdir -p /Vrac/21500050/pystk2-project'
rsync -av --exclude=__pycache__ src configs remote_scripts pyproject.toml uv.lock \
  .python-version README.md docs \
  ppti-14-302-13:/Vrac/21500050/pystk2-project/

ssh ppti-14-302-13 \
  'cd /Vrac/21500050/pystk2-project && uv sync --locked'
```

SSH authentication and tmux must already work. The directory/environment are
assumed to be shared across hosts; otherwise prepare each host individually.
Do not copy the macOS `.venv` to Linux. Workers use the prepared Python directly
rather than concurrently running `uv sync` in a shared environment. Finish or
stop existing jobs before changing shared code/environment they depend on.

The config folders were reorganized. Sync **both** `configs/` and
`remote_scripts/` together with `src/` so workers use the updated paths.

## Launch and inspect

```sh
bash remote_scripts/report.sh launch --dry-run
bash remote_scripts/report.sh launch
```

The dry run prints the plan without SSH connections or training. The launcher
starts detached tmux sessions, tries each configured host, and exits nonzero if
any launch fails. Repeated launches do not overwrite existing outputs. Use a new
experiment name for another fresh sweep.

The first seed writes:

```text
runs/report-sac-v2-lr0p0001-seed1/part-1/
runs/remote_logs/report-sac-v2-lr0p0001-seed1-part1.log
runs/remote_logs/report-sac-v2-lr0p0001-seed1-part1.exit
```

Output is mirrored to tmux and the log. The `.exit` file is written when the job
ends; `0` means success. Abrupt termination may prevent its creation.

```sh
ssh -t ppti-14-302-12 'tmux attach -t report-sac-v2-lr0p0001-seed1-part1'
ssh ppti-14-302-13 \
  'tail -n 80 /Vrac/21500050/pystk2-project/runs/remote_logs/report-sac-v2-lr0p0001-seed1-part1.log'
```

SAC collects 10k warmup steps before updates. Evaluation starts at 25k steps;
aggregate scores appear after all configured tracks finish evaluating.

## Collect report results

After all ten part-1 exit files contain 0, copy the evaluation data locally.

```sh
mkdir -p runs
rsync -av --include='report-*-v2-lr0p0001-seed*/' --include='*/' \
  --include='*.json' --exclude='*' \
  'ppti-14-302-13:/Vrac/21500050/pystk2-project/runs/report-*-v2-lr0p0001-seed*' runs/
```

Compare `benchmark_500000.json` across seeds at the common evaluation
point. Report the mean and sample standard deviation over five seed summaries
per algorithm. These are training evaluations, not held-out test scores.

## Stop and continue

```sh
bash remote_scripts/report.sh close --dry-run
bash remote_scripts/report.sh close

# Optional SAC-only extension beyond the report budget
bash remote_scripts/continue_sac_remote.sh 500000 --dry-run
bash remote_scripts/continue_sac_remote.sh 500000
```

Stopping targets only this report batch's panes and preserves periodic checkpoints.
Continuation creates the next `part-N` for each seed. It resumes the latest part's
final checkpoint or its numerically latest periodic SAC checkpoint. Keep the
experiment name unchanged when continuing. Continuation dry runs inspect remote
checkpoint paths but start no training.

If a replay buffer accompanies the latest final model, continuation restores it.
By default `run.save_replay_buffer = false`; policy/optimizers/normalization are
restored and SAC fills a fresh warmup buffer. Enable replay saving before the
source run to retain replay at normal completion. Periodic models do not include
replay; replay files can be large. See [training](training.md).

Standalone SAC script overrides include `PYSTK_REMOTE_PROJECT_DIR`, `PYSTK_REMOTE_PYTHON`,
`PYSTK_EXPERIMENT_NAME` and `PYSTK_SAC_REMOTE_CONFIG` (a custom shell config).

## Historical PPO workflows

PPO launch/stop/continue entry points retain their names. Their settings now live
under `remote_scripts/configs/`: `ppo.sh`, `ppo-rewards.sh` and
`ppo-continuous.sh`. The earlier matched reward/seed experiments and branching
commands are documented in [the PPO remote reference](remote-ppo.md).
