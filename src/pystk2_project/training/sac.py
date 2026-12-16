"""Train SB3 SAC with four racing controls and short observation/action history."""

from .train import main

if __name__ == '__main__':
    main(default_config='configs/sac/all-tracks.toml')
