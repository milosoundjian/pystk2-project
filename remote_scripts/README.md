# Remote launch scripts

**Report experiment** · [Prepare the shared environment and collect results](../docs/remote-training.md).
Preview all five PPO and five SAC runs with `bash remote_scripts/report.sh launch --dry-run`.
After setup, launch with `bash remote_scripts/report.sh launch`.

Start with [the remote training guide](../docs/remote-training.md). All entry
points run from the repository root. They use SSH and detached tmux sessions.

| Workflow | Settings | Launch | Stop | Continue |
| --- | --- | --- | --- | --- |
| SAC only, 5 seeds, 500k steps each | `configs/sac.sh` | `launch_sac_remote.sh` | `close_sac_remote.sh` | `continue_sac_remote.sh N` |
| PPO learning-rate/seed sweep | `configs/ppo.sh` | `launch_remote.sh` | `close_remote.sh` | `continue_remote.sh N` |
| PPO continuous reward sweep | `configs/ppo-continuous.sh` | `launch_continuous_sweep.sh` | `close_continuous_sweep.sh` | `launch_continuous_sweep.sh --continue --timesteps N` |
| PPO reward branches | `configs/ppo-rewards.sh` | `launch_reward_sweep.sh` | `close_reward_sweep.sh` | `launch_reward_sweep.sh --continue --timesteps N` |

For example:

```sh
bash remote_scripts/report.sh launch --dry-run
bash remote_scripts/report.sh launch
```

Sync the updated project and prepare its shared environment first, as described
in [remote training](../docs/remote-training.md). Dry-run launch commands do not
start jobs. Existing runs/logs are never overwritten. The shared
`run_experiment.sh`, `common.sh` and `reward_common.sh` provide worker execution,
quoting, validation, checkpoint selection and tmux handling.

The earlier PPO reward/branch details remain in
[the PPO remote reference](../docs/remote-ppo.md). Default machine lists and seeds
are declared in the corresponding config files; changing one sweep does not
change another sweep's config.
