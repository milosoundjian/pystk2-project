# Remote PPO runs

These scripts start one independent all-track PPO run on each configured PPTI
machine. They use SSH and detached tmux sessions; closing your local terminal
does not stop the jobs. They do not synchronize weights between machines.

The sweep template is defined in `remote_config.sh` (only uncommented machines,
seeds and learning rates are launched):

- Shared project: `/Vrac/21500050/pystk2-project`.
- Machines `ppti-14-302-01` through `ppti-14-302-12`.
- Six seeds (1–6) at learning rate `0.0001`, and the same seeds at `0.0002`.
- All tracks on every machine, using `configs/ppo-all-tracks.toml`.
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
`remote_config.sh` (or set `PYSTK_REMOTE_PYTHON` locally). That environment must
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
  --config configs/ppo-all-tracks.toml \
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
