# Evaluate, export and submit

Commands run from the repository root. Always keep a checkpoint and its own
`.normalization.npz` companion together. Evaluation and export detect SB3 SAC
or PPO automatically, including historical PPO checkpoints.

## Evaluate or watch one policy

```sh
uv run python -m pystk2_project.training.evaluate \
  --config configs/sac/all-tracks.toml \
  --model runs/sac-safeguards-500k/best/best_model.zip \
  --episodes 3 --output reports/sac-validation.json

uv run python -m pystk2_project.training.evaluate \
  --config configs/sac/all-tracks.toml \
  --model runs/sac-safeguards-500k/best/best_model.zip \
  --track lighthouse --episodes 1 --render
```

The saved model determines its action mode, history and normalization. The
benchmark config determines the race/reward settings. Keep the target race
clock at 10 Hz for this SAC baseline. `--split selection|validation|test` chooses
the configured fixed seed; `--seed` overrides it. Competition exclusions apply
to automatic and explicit track lists.

Rank comparable JSON evaluation reports with:

```sh
uv run python -m pystk2_project.training.compare \
  reports/run-a.json reports/run-b.json --output reports/ranking.json
```

Comparison rejects differing benchmark protocol signatures. Rank by finish rate,
then mean final position, then normalized completion length rather than comparing
training rewards from different reward functions.

## Select among copied remote runs

Copy run directories into `runs/`, retaining each checkpoint's statistics.
First list candidates without starting races:

```sh
uv run python scripts/select_best_policy.py --runs runs --list
```

Then benchmark candidates using a common config and export the winner:

```sh
uv run python scripts/select_best_policy.py \
  --runs runs --config configs/sac/all-tracks.toml \
  --episodes 3 --work-dir reports/sac-selection --output dist/submission-sac
```

Candidates include each part's best/final policy and latest periodic checkpoint.
`--all-checkpoints` includes older periodic checkpoints; byte-identical
policy/statistics pairs are deduplicated. `--track lighthouse --episodes 1` is a
small diagnostic, not an all-track selection benchmark. Evaluating many policies
across every track can take a long time.

The work directory contains the leaderboard, winner manifest, frozen candidate
snapshots and cached evaluations. Compatible reports can be reused on rerun;
failed candidates are recorded without changing the source checkpoints. The
winner is the strongest evaluated candidate, not a guarantee of winning future
races. Selection exports files but does not upload them.

## Export one checkpoint

```sh
uv run python -m pystk2_project.training.export \
  --model runs/sac-safeguards-500k/best/best_model.zip \
  --output dist/submission-sac
```

Choose a new output directory if it already exists. The export contains the
platform `agent.py` shim, inference wrappers, weights and matching normalization.
SAC uses the same history update/reset behavior during inference as in training.
Training code, replay buffers and logs are not included.

## Check and submit

```sh
uv run scripts/check_submission.py dist/submission-sac
```

The checker uses its standalone uv environment pinned to the platform runtime.
It validates the flat upload files and runs a short platform-style race. Local
training and the submission environment can have different package versions,
so a successful local preview does not replace this check. See the
[challenge page](https://ml-arena.com/viewchallenge/169) for platform requirements.

Create an API key from your ML-Arena profile and keep it in the ignored root
`.env` file as `MLARENA_API_KEY`, or provide it through the environment/prompt.
Then, when ready to upload and deploy:

```sh
uv run scripts/submit.py dist/submission-sac --name SAC
```

This command **uploads and deploys a submission**, then follows its evaluation.
The script remembers the submission ID in `.mlarena_submission`; deployed
submissions cause a new submission to be created on the next call. Optional
flags include `--new`, `--submission-id` and `--no-wait`. Use `--help` for details.
For manual submission, upload the flat files inside the export directory and
select the SuperTuxKart runtime.
