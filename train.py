import argparse, os
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.noise import NormalActionNoise

ALGOS = {"ppo": PPO, "sac": SAC, "td3": TD3}

p = argparse.ArgumentParser()
p.add_argument("--algo", required=True, choices=ALGOS)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=200_000)  # same budget for every algorithm
p.add_argument("--lr", type=float, default=None)      # only for the hyperparameter study
p.add_argument("--tag", default="")
a = p.parse_args()

name = f"{a.algo}{a.tag}_s{a.seed}"
os.makedirs("logs", exist_ok=True)
env = Monitor(gym.make("HalfCheetah-v5"), f"logs/{name}")
eval_env = Monitor(gym.make("HalfCheetah-v5"))

kwargs = {}
if a.lr is not None:
    kwargs["learning_rate"] = a.lr
# SB3's TD3 has no exploration noise by default, so I add Gaussian noise (std 0.1)
if a.algo == "td3":
    n = env.action_space.shape[0]
    kwargs["action_noise"] = NormalActionNoise(np.zeros(n), 0.1 * np.ones(n))

model = ALGOS[a.algo]("MlpPolicy", env, seed=a.seed, verbose=0,
                      tensorboard_log="tb/", device="cpu", **kwargs)
model.learn(a.steps,
            callback=EvalCallback(eval_env, eval_freq=5000, n_eval_episodes=5,
                                  log_path=f"eval/{name}", deterministic=True),
            tb_log_name=name)
model.save(f"models/{name}")
print("done", name)