"""Shared-library SAC/PPO baselines; not a claim of original SAC source recovery."""
import torch
from stable_baselines3 import SAC, PPO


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
    return {"sac":SAC,"ppo":PPO}[algorithm](
        "MlpPolicy",env,seed=seed,device=device,verbose=0,
        gamma=train["gamma"],learning_rate=train["learning_rate"],
        policy_kwargs={"net_arch":train["net_arch"],"activation_fn":torch.nn.ReLU},**params)

