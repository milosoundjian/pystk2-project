# PySTK2 reinforcement learning

**Report experiment** (v2, original environment reward) · [Prepare the shared environment and collect results](docs/remote-training.md).
Preview all five PPO and five SAC runs with `bash remote_scripts/report.sh launch --dry-run`.
After setup, launch with `bash remote_scripts/report.sh launch`.

Train SuperTuxKart agents with Stable-Baselines3 **SAC** or **PPO**. Every race
contains one learner and three built-in AI opponents. Training and evaluation
exclude `minigolf`, `mines`, `stk_enterprise` and `xr591`.

The current SAC baseline learns acceleration, steering, drift and nitro at
**10 Hz**, using the current observation and three previous observation/action
pairs. Drift hysteresis, energy-aware nitro and stalled-kart recovery provide
configurable safeguards. Unused held-powerup information, engine timing and
front-point coordinates are excluded from policy inputs. It trains from scratch
using online experience. The standalone SAC example below uses -1 per step, with gamma 0.999
and a 3000-step race limit; see the training guide for actor-only warm starting.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run from the repository root:

```sh
uv sync --locked
```

Python 3.12 is selected by `.python-version`. The first race may download game
assets. Keep `.env`, local environments and generated artifacts out of commits.

## Train SAC

```sh
uv run pystk2-train --config configs/sac/all-tracks.toml \
  --run-dir runs/sac-safeguards-500k

uv run tensorboard --logdir runs/sac-safeguards-500k/tensorboard
```

The default budget is **500,000 steps**. Initial random exploration lasts 10k
steps; all-track evaluation runs every 25k steps. Best-checkpoint selection
prioritizes finish rate, then race position, then completion time. Each run
gets its own directory; existing runs are never overwritten.

To preview the saved best policy, using the same normalization and history:

```sh
uv run python -m pystk2_project.training.evaluate \
  --config configs/sac/all-tracks.toml \
  --model runs/sac-safeguards-500k/best/best_model.zip \
  --track lighthouse --episodes 1 --render
```

## Workflows

| Task | Guide |
| --- | --- |
| SAC/PPO settings, history, checkpoints and continuation | [Training](docs/training.md) |
| Ten-machine PPO and SAC report launch, logs, stopping and continuation | [Remote training](docs/remote-training.md) |
| Benchmark candidates, export, preview and submit | [Evaluation and submission](docs/submission.md) |
| Earlier PPO driving/racing experiments | [PPO experiments](docs/ppo-experiments.md) |
| Earlier PPO remote sweeps and reward branches | [PPO remote reference](docs/remote-ppo.md) |

## Layout

```text
configs/
  sac/                    # Current SAC baseline
  ppo/                    # PPO baselines and reward variants
docs/                     # Workflow guides
remote_scripts/
  configs/                # Host, seed and remote-sweep settings
  *.sh                    # Launch/stop/continue entry points
scripts/                  # Policy selection and submission commands
src/pystk2_project/
  observations.py         # Observation, action, recovery and history wrappers
  actors.py               # SB3 checkpoint loading and inference
  agent.py                # Platform protocol shim
  pystk_actor.py          # Exported policy configuration
  training/               # Shared PPO/SAC training and evaluation pipeline
tests/                    # Unit and integration tests
runs/                     # Generated checkpoints and TensorBoard logs
reports/                  # Generated benchmark reports/candidate snapshots
dist/                     # Generated inference exports and package builds
```

Algorithm configs are now grouped under `configs/sac/` and `configs/ppo/`.
Remote settings live under `remote_scripts/configs/`. The command entry points
remain the same; use the updated config paths in the guides. Historical run
configs and existing exports are preserved as records of their original runs.

## Development

```sh
uv run python -m unittest discover -s tests
bash remote_scripts/report.sh launch --dry-run
```

Dry runs validate the launch plan without starting training. See the remote
guide before synchronizing code to a shared machine directory.
