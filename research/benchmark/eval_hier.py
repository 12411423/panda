"""Deterministic hierarchical SAC evaluation on the Stage 1 fixed scenes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from sac_mujoco.config import ROOT, load_config

if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))  # Also support python research/benchmark/eval_hier.py.

from research.benchmark.eval_fixed import SCENES_PATH, _summarize
from sac_mujoco.envs.panda_hier import HIER_CONFIG, LAYOUTS, PLANNER_MODES, PandaHierEnv
from sac_mujoco.training import dump


def validation_subset(scenes, per_layout):
    if per_layout < 1:
        raise ValueError("validation_per_layout must be positive")
    subset = []
    for layout in LAYOUTS:
        group = [s for s in scenes if s["layout"] == layout and s["solvable"]][:per_layout]
        if len(group) != per_layout:
            raise ValueError(f"Insufficient known-solvable {layout} scenes")
        subset.extend(group)
    return subset


def evaluate_scenes(agent, env, scenes, *, freeze_objects=True):
    records = []
    for scene in scenes:
        options = {k: scene[k] for k in ("goal_position", "num_obstacles", "obstacle_positions", "layout")}
        obs, _ = env.reset(seed=scene["seed"], options=dict(options, freeze_objects=freeze_objects))
        while True:
            action, _ = agent.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        records.append(dict(scene_id=scene["scene_id"], layout=scene["layout"], solvable=scene["solvable"],
                            reach=info["reached"], success=info["is_success"], no_collision=info["no_collision"],
                            min_link_clearance=info["min_link_clearance"], final_distance=info["distance"],
                            replan_count=info["replan_count"], planning_time_ms=info["planning_time_ms"],
                            plan_source=info["plan_source"]))
    return records


def main():
    from stable_baselines3 import SAC

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HIER_CONFIG)
    parser.add_argument("--planner-mode", choices=PLANNER_MODES)
    parser.add_argument("--scenes", type=Path, default=SCENES_PATH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--speed-mult", type=float, default=1.0)
    parser.add_argument("--safety-shield", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.planner_mode:
        cfg["hierarchy"]["planner_mode"] = args.planner_mode
    if args.dynamic and args.speed_mult != 1.0:
        cfg["task"]["goal_motion_frequency"] = float(cfg["task"]["goal_motion_frequency"]) * args.speed_mult
        cfg["task"]["obstacle_motion_frequency"] = float(cfg["task"]["obstacle_motion_frequency"]) * args.speed_mult
    if args.safety_shield:
        cfg["hierarchy"]["safety_shield"] = True
    scenes = json.loads(args.scenes.read_text())["scenes"]
    agent = SAC.load(args.checkpoint, device="cpu")
    env = PandaHierEnv(args.config, config=cfg, evaluation=True)
    try:
        episodes = evaluate_scenes(agent, env, scenes, freeze_objects=not args.dynamic)
    finally:
        env.close()
    summary = _summarize(episodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump(args.output, dict(checkpoint=str(args.checkpoint), scenes_file=str(args.scenes), config=str(args.config),
                           planner_mode=env.planner_mode, rrt_iters=env.planner.rrt_iters,
                           summary=summary, episodes=episodes))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
