# Training configs

Use configs from the repository root with `uv run pystk2-train --config PATH`.

| Config | Purpose |
| --- | --- |
| `sac/racing-original-reward.toml` | Report SAC with the unmodified environment reward |
| `sac/all-tracks.toml` | Current 500k-step online SAC, four controls, three history pairs, 10 Hz |
| `ppo/racing-original-reward.toml` | Fresh 500k-step PPO with current MLP/history/safeguards and unmodified environment reward |
| `ppo/racing-time-cost.toml` | Fresh 500k-step PPO, four controls/history/safeguards, -1 per step, gamma 0.999 |
| `ppo/lighthouse.toml` | Original Lighthouse PPO baseline; trainer default |
| `ppo/all-tracks.toml` | Multi-discrete PPO on eligible tracks |
| `ppo/all-tracks-position-cost.toml` | PPO with position-dependent time cost |
| `ppo/all-tracks-position-cost-mild.toml` | Milder position-dependent time cost |
| `ppo/continuous-all-tracks.toml` | Two-control continuous PPO with control reward |
| `ppo/continuous-all-tracks-original.toml` | Two-control PPO with the environment reward |
| `ppo/continuous-all-tracks-position-cost.toml` | Two-control PPO with position-dependent time cost |

Training configs describe race, reward and learner settings. Machine/seed
assignment lives separately in `remote_scripts/configs/`. Shared config validation
is in `src/pystk2_project/training/config.py`. Historical configs saved inside
existing `runs/` are retained unchanged.
