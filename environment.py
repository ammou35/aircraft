from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

DENSITY = {"low": 3, "medium": 5, "high": 8}
GYM_ID = "HorizontalCREnv-v0"
BLUESKY_DIR = Path(__file__).resolve().parent / "runtime" / "bluesky"


def patch_bluesky():
    from bluesky.traffic import windfield

    original = windfield.Windfield.getdata

    if getattr(original, "patched", False):
        return

    def getdata(self, lat, lon, alt=0.0):
        if isinstance(lat, (np.ndarray, list)):
            return original(self, lat, lon, alt)

        n, e = original(
            self, np.array([lat]), np.array([lon]), alt
        )

        return float(np.ravel(n)[0]), float(np.ravel(e)[0])

    getdata.patched = True
    windfield.Windfield.getdata = getdata


def make_environment(density="medium"):
    import bluesky
    import bluesky_gym
    import gymnasium as gym
    from bluesky_gym.envs import horizontal_cr_env as module

    patch_bluesky()

    if GYM_ID not in gym.registry:
        bluesky_gym.register_envs()

    module.NUM_INTRUDERS = DENSITY[density]

    BLUESKY_DIR.mkdir(parents=True, exist_ok=True)
    initialize = partial(bluesky.init, workdir=BLUESKY_DIR)

    with patch.object(bluesky, "init", initialize):
        env = gym.make(
            GYM_ID,
            render_mode=None,
            disable_env_checker=True
        )

    assert env.observation_space["intruder_distance"].shape == (
        DENSITY[density],
    )

    return env