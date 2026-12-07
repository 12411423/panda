"""Shared-library SAC/PPO baselines; not a claim of original SAC source recovery."""
from dataclasses import dataclass

import torch
from stable_baselines3 import SAC, PPO


@dataclass(frozen=True)
class LinearSchedule:
    """Interpolate between the rates as SB3's remaining progress falls from 1 to 0."""

    start: float
    end: float

    def __call__(self, progress_remaining: float) -> float:
        progress_remaining = min(1.0, max(0.0, progress_remaining))
        return progress_remaining * self.start + (1.0 - progress_remaining) * self.end


def build_agent(algorithm, env, config, *, seed, device):
    if algorithm not in ("sac","ppo"):
        raise ValueError("algorithm must be sac or ppo")
    train=config["training"]
    params=dict(config["algorithms"][algorithm])
    if algorithm=="sac":
        if "target_entropy" in params:
            params.pop("target_entropy_scale",None)
        else:
            scale=params.pop("target_entropy_scale")
            params["target_entropy"]=-float(scale)*int(env.action_space.shape[0])
    torch.set_num_threads(train["cpu_threads"])
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; no CPU fallback")
        value=torch.ones((16,16),device=device);(value@value).sum().item()
    learning_rate = train["learning_rate"]
    learning_rate_end = train.get("learning_rate_end")
    if learning_rate_end is not None:
        learning_rate = LinearSchedule(learning_rate, learning_rate_end)
    return {"sac":SAC,"ppo":PPO}[algorithm](
        "MlpPolicy",env,seed=seed,device=device,verbose=0,
        gamma=train["gamma"],learning_rate=learning_rate,
        policy_kwargs={"net_arch":train["net_arch"],"activation_fn":torch.nn.ReLU},**params)

