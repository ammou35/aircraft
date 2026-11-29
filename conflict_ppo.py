import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from pathlib import Path
from uuid import uuid4
from environment import make_environment


def train_ppo(total_steps):
    env = Monitor(make_environment(), filename="training.monitor.csv")
    try:
        model = PPO(
            "MultiInputPolicy",
            env,
            learning_rate=0.0003,
            seed=0,
            device="cpu",
            verbose=1,
        )
        model.learn(total_timesteps=total_steps)
        model.save("ppo_model")
    finally:
        env.close()


def run_episode(env, choose_action, seed):
    observation, info = env.reset(seed=seed)
    episode_return = 0.0
    decisions = 0

    while True:
        action = choose_action(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        episode_return += float(reward)
        decisions += 1

        if terminated or truncated:
            return decisions, episode_return, terminated, truncated, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2_048)
    args = parser.parse_args()

    train_ppo(args.steps)
    model = PPO.load("ppo_model", device="cpu")

    def choose_ppo_action(observation):
        action, _ = model.predict(observation, deterministic=True)
        return action

    env = make_environment()
    try:
        decisions, score, terminated, truncated, info = run_episode(
            env, choose_ppo_action, seed=100
        )
        print(f"Evaluation decisions: {decisions}")
        print(f"Evaluation episode return: {score:.3f}")
        print(f"Terminated: {terminated}, truncated: {truncated}")
        print("Final environment diagnostics:", info)
    finally:
        env.close()