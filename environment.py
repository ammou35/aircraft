from functools import partial
from pathlib import Path
from unittest.mock import patch

import bluesky
import bluesky_gym
import gymnasium as gym

bluesky_gym.register_envs()

BLUESKY_DIR = Path(__file__).resolve().parent / "runtime" / "bluesky"


def make_environment():
    BLUESKY_DIR.mkdir(parents=True, exist_ok=True)
    initialize_bluesky = partial(bluesky.init, workdir=BLUESKY_DIR)

    with patch.object(bluesky, "init", initialize_bluesky):
        return gym.make("HorizontalCREnv-v0", render_mode=None)