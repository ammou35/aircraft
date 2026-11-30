import argparse
from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor

from environment import DENSITY, make_environment


def train_rl(total_steps, density="medium"):
    output = Path("results") / density
    output.mkdir(parents=True, exist_ok=True)

    env = Monitor(
        make_environment(density),
        filename=str(output / "training.monitor.csv")
    )

    try:
        model = SAC(
            "MultiInputPolicy",
            env,
            learning_rate=0.0003,
            seed=0,
            device="cpu",
            verbose=1
        )

        model.learn(total_timesteps=total_steps)
        model.save(output)

    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--density", choices=DENSITY, default="medium")

    args = parser.parse_args()
    train_rl(args.steps, args.density)