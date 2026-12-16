"""Transfer a SAC actor while relearning values for a changed reward/horizon."""

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback


class FreezeSACActor(BaseCallback):
    """Collect with the transferred stochastic actor while fresh critics learn.

    This is counted in new environment transitions, not gradient updates. SAC's
    critics and entropy coefficient continue training. No historical replay or
    actor/critic optimizer state is transferred.
    """

    def __init__(self, steps):
        super().__init__()
        if type(steps) is not int or steps < 0:
            raise ValueError('Actor freeze steps must be a nonnegative integer')
        self.steps = steps
        self.frozen = False

    def _on_training_start(self):
        self.start = self.num_timesteps
        if self.steps:
            self.model.actor.requires_grad_(False)
            self.frozen = True
            print(f'[warm-start] Actor fixed for {self.steps} transitions while fresh critics learn', flush=True)

    def _on_step(self):
        if self.frozen and self.num_timesteps - self.start >= self.steps:
            self.model.actor.requires_grad_(True)
            self.frozen = False
            print(f'[warm-start] Actor updates enabled at step {self.num_timesteps}', flush=True)
        return True

    def _on_training_end(self):
        self.model.actor.requires_grad_(True)
        self.frozen = False


def transfer_actor(model, source):
    if not isinstance(model, SAC) or not isinstance(source, SAC):
        raise ValueError('Actor-only warm start currently supports SB3 SAC')
    if model.observation_space != source.observation_space or model.action_space != source.action_space:
        raise ValueError('Warm-start checkpoint spaces do not match the new environment')
    # Strictly copy all actor weights (including stochastic output heads), but
    # leave fresh critics, targets, optimizers and entropy temperature untouched.
    model.actor.load_state_dict(source.actor.state_dict(), strict=True)
    model.learning_starts = 0  # Collect with the actor immediately, not random warmup.
