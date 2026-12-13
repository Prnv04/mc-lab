"""Deep RL agents (stable-baselines3): DQN on the action grid, PPO on a continuous fraction.

Both are trained in ``InventoryEnv`` and evaluated in the vectorized simulator
through ``sb3_policy``; every action they request still goes through the env's
projection, so the hard constraints hold for them too.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from mclab.rl.env import InventoryEnv, Spec, State, action_grid, obs_vector
from mclab.rl.market import Day

DaySampler = Callable[[np.random.Generator], Day]


def make_env(spec: Spec, sampler: DaySampler, discrete: bool, reward_scale: float, invalid_penalty: float,
             seed: int) -> Callable[[], InventoryEnv]:
    return lambda: InventoryEnv(spec, sampler, discrete=discrete, reward="expected", reward_scale=reward_scale,
                                invalid_penalty=invalid_penalty, seed=seed)


def train_dqn(spec: Spec, sampler: DaySampler, steps: int, seed: int, reward_scale: float,
              invalid_penalty: float = 0.05, **kw: Any) -> DQN:
    torch.set_num_threads(1)
    env = make_env(spec, sampler, True, reward_scale, invalid_penalty, seed)()
    params = dict(learning_rate=5e-4, buffer_size=200_000, learning_starts=5_000, batch_size=256, gamma=1.0,
                  train_freq=4, target_update_interval=2_000, exploration_fraction=0.4,
                  exploration_final_eps=0.02, policy_kwargs={"net_arch": [128, 128]})
    params.update(kw)
    model = DQN("MlpPolicy", env, seed=seed, verbose=0, device="cpu", **params)
    return model.learn(total_timesteps=steps)


def train_ppo(spec: Spec, sampler: DaySampler, steps: int, seed: int, reward_scale: float, n_envs: int = 8,
              **kw: Any) -> PPO:
    torch.set_num_threads(1)
    venv = DummyVecEnv([make_env(spec, sampler, False, reward_scale, 0.0, seed * 100 + i) for i in range(n_envs)])
    params = dict(learning_rate=3e-4, n_steps=512, batch_size=512, n_epochs=10, gamma=1.0, gae_lambda=0.95,
                  ent_coef=0.0, policy_kwargs={"net_arch": [128, 128], "log_std_init": -1.0})
    params.update(kw)
    model = PPO("MlpPolicy", venv, seed=seed, verbose=0, device="cpu", **params)
    return model.learn(total_timesteps=steps)


def sb3_policy(model: Any, discrete: bool):
    """A batch policy for ``env.simulate`` from a trained model (deterministic actions)."""
    def pol(st: State, spec: Spec, day: Day) -> np.ndarray:
        rv = np.zeros(len(st.q)) if st.rv is None else st.rv
        a, _ = model.predict(obs_vector(spec, day, st, rv), deterministic=True)
        if discrete:
            return action_grid(spec)[np.asarray(a, dtype=np.int64).ravel()]
        return np.rint(np.clip(np.asarray(a, dtype=float).ravel(), -1, 1) * spec.cap).astype(np.int64)
    return pol
