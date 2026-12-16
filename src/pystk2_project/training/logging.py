"""Append resumed training to an existing TensorBoard time series safely."""

from pathlib import Path

from stable_baselines3.common.logger import configure
from tensorboard.backend.event_processing.event_file_loader import EventFileLoader


def append_tensorboard_run(model, directory):
    """Use an exact existing run directory, rather than a new PPO_N/SAC_N child.

    Keep original event files untouched and reject an older checkpoint that
    would write overlapping/backward steps. Checkpoints remain in the new output
    directory; only the TensorBoard time series is shared.
    """
    directory = Path(directory).resolve()
    files = sorted(directory.glob('events.out.tfevents.*')) if directory.is_dir() else []
    if not files:
        raise ValueError(f'No TensorBoard event files found in {directory}; pass the exact PPO_N/SAC_N folder')
    latest = 0
    for path in files:
        for event in EventFileLoader(str(path)).Load():
            if event.summary.value:
                latest = max(latest, int(event.step))
    if latest > model.num_timesteps:
        raise ValueError(f'TensorBoard reaches step {latest}, but the checkpoint is at {model.num_timesteps}; '
                         'resume the final/latest checkpoint or use separate logs')
    model.tensorboard_log = str(directory.parent)
    model.set_logger(configure(str(directory), ['stdout', 'tensorboard']))
    return directory
