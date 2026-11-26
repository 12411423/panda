"""Paired far-regime cases and the guide's episode/step metric denominators."""
import contextlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from .envs.panda_paper_like import PandaPaperLikeEnv
from .config import ROOT,file_sha256,load_config


@contextlib.contextmanager
def preserve_rng():
    py,nu,tc=random.getstate(),np.random.get_state(),torch.random.get_rng_state()
    cu=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(py);np.random.set_state(nu);torch.random.set_rng_state(tc)
        if cu is not None:
            torch.cuda.set_rng_state_all(cu)


def evaluate_agent(agent, config_path, *, config=None, episodes=20, seed_start=10000,
                   obstacle_counts=(1,2,3,4,5), blocked_only=False):
    if episodes<1 or not obstacle_counts or len(set(obstacle_counts))!=len(obstacle_counts):
        raise ValueError("Positive episode count and unique obstacle counts required")
    records=[];groups=[]
    candidate=load_config(config_path) if config is None else config
    benchmark=candidate['evaluation'].get('task_config')
    evaluation_path=ROOT/benchmark if benchmark else Path(config_path)
    evaluation_config=load_config(evaluation_path) if benchmark else config
    if benchmark and file_sha256(evaluation_path)!=candidate['evaluation']['task_config_sha256']:
        raise ValueError('Fixed benchmark configuration changed; refusing evaluation')
    force_unblocked=bool(candidate["evaluation"].get("force_unblocked_normal",False))
    env=PandaPaperLikeEnv(evaluation_path,config=evaluation_config,evaluation=True)
    try:
        env.set_curriculum(1.0)
        for k in obstacle_counts:
            if not 0<=k<=5 or blocked_only and k<2:
                raise ValueError("Blocked cases require at least two obstacles")
            group=[]
            for index in range(episodes):
                seed=int(seed_start+k*100000+index)
                options={"num_obstacles":int(k)}
                if blocked_only:
                    options["blocked"]=True
                elif force_unblocked:
                    options["blocked"]=False
                obs,reset_info=env.reset(seed=seed,options=options)
                initial=dict(tcp=env.tcp.tolist(),goal=env.goal.tolist(),obstacles=env.obstacles[:k].tolist(),
                             waypoint=env.waypoint.tolist(),blocked=env.blocked)
                done=False;total=0.0;safe=accurate=0;distances=[];errors=[];steps=0
                waypoint_reached=False
                while not done:
                    action,_=agent.predict(obs,deterministic=True)
                    obs,reward,terminated,truncated,info=env.step(action)
                    total+=reward;steps+=1;safe+=int(not info["collision"])
                    waypoint_reached=waypoint_reached or bool(initial["blocked"] and not info["waypoint_active"])
                    accurate+=int(not info["collision"] and info["distance"]<=env.config["task"]["accuracy_tolerance"])
                    if info["min_distance"] is not None:
                        distances.append(info["min_distance"])
                    errors.append(info["distance"])
                    done=terminated or truncated
                    if steps>env.config["task"]["max_episode_steps"]:
                        raise RuntimeError("Environment failed to end at its own horizon")
                record=dict(num_obstacles=k,seed=seed,steps=steps,episode_return=float(total),
                            initial=initial,reach=bool(info["reached"]),no_collision=bool(info["no_collision"]),
                            success=bool(info["is_success"]),safe_rate=safe/steps,accuracy=accurate/steps,
                            waypoint_reached=waypoint_reached,min_goal_distance=float(min(errors)),
                            final_distance=float(info["distance"]),min_distance_mean=float(np.mean(distances)) if distances else None,
                            position_rmse=float(np.sqrt(np.mean(np.square(errors)))),
                            terminated=bool(terminated),truncated=bool(truncated))
                group.append(record);records.append(record)
            groups.append(dict(num_obstacles=k,episodes=len(group),
                               success_rate=float(np.mean([x["success"] for x in group])),
                               reach_rate=float(np.mean([x["reach"] for x in group])),
                               no_collision_rate=float(np.mean([x["no_collision"] for x in group])),
                               blocked_episodes=sum(x["initial"]["blocked"] for x in group),
                               blocked_success_rate=float(np.mean([x["success"] for x in group if x["initial"]["blocked"]])) if any(x["initial"]["blocked"] for x in group) else None,
                               blocked_waypoint_reach_rate=float(np.mean([x["waypoint_reached"] for x in group if x["initial"]["blocked"]])) if any(x["initial"]["blocked"] for x in group) else None,
                               mean_safe_rate=float(np.mean([x["safe_rate"] for x in group])),
                               mean_accuracy=float(np.mean([x["accuracy"] for x in group])),
                               final_distance_mean=float(np.mean([x["final_distance"] for x in group])),
                               min_distance_mean=float(np.mean([x["min_distance_mean"] for x in group])) if k else None,
                               position_rmse_mean=float(np.mean([x["position_rmse"] for x in group])),
                               return_mean=float(np.mean([x["episode_return"] for x in group]))))
    finally:
        env.close()
    return dict(implementation="guide_reconstruction_v1",regime="far_curriculum_1.0",blocked_only=blocked_only,
                force_unblocked_normal=force_unblocked,
                evaluation_config=str(evaluation_path.resolve()),evaluation_config_sha256=file_sha256(evaluation_path),
                groups=groups,episodes=records,macro_success=float(np.mean([g["success_rate"] for g in groups])),
                denominators=dict(reach_rate="episodes ever within 0.10m / episodes",
                                  no_collision_rate="episodes without any native robot-obstacle contact / episodes",
                                  success_rate="reach AND no_collision / episodes",
                                  mean_safe_rate="per-episode noncollision control steps / control steps, then episode mean",
                                  mean_accuracy="per-episode steps within 0.05m AND no contact / control steps, then episode mean"))


def load_checkpoint(path, *, config=None, algorithm=None, device="cpu"):
    from stable_baselines3 import SAC,PPO
    checkpoint=Path(path).resolve()
    manifest_path=checkpoint.parent/"manifest.json"
    if manifest_path.is_file():
        manifest=json.loads(manifest_path.read_text())
        if algorithm is not None and algorithm!=manifest["algorithm"]:
            raise ValueError("Checkpoint algorithm does not match requested algorithm")
        algorithm=manifest["algorithm"]
        if config is not None and config!=manifest["effective_config"]:
            raise ValueError("Checkpoint effective task configuration differs from evaluation config")
    if algorithm not in ("sac","ppo"):
        raise ValueError("Need a manifest or explicit --algorithm sac|ppo")
    if checkpoint.suffix!=".zip":
        raise ValueError("Reconstructed SB3 checkpoints are .zip; original Windows .pt files are not interchangeable")
    return {"sac":SAC,"ppo":PPO}[algorithm].load(checkpoint,device=device)

