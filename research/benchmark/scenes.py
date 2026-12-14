"""Generate and C-space pre-screen fixed benchmark scenes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from sac_mujoco.config import ROOT, load_config

if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from research.planner.joint_path import MuJoCoArmChecker, rrt_connect
from research.planner.waypoint import _orthonormal_frame
from sac_mujoco.envs.panda_paper_like import PandaPaperLikeEnv

ALIGNED_CONFIG = ROOT / "configs/panda_v14_aligned.yaml"
OUT_PATH = ROOT / "runs/student1/stage1_planner/fixed_scenes_dev160.json"
DEFAULT_SEED = 70000


def _sample_far_goal(rng: np.random.Generator, start: np.ndarray, low: np.ndarray, high: np.ndarray, radii=(0.34, 0.42)) -> np.ndarray:
    for _ in range(500):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        goal = start + d * rng.uniform(*radii)
        if np.all(goal >= low + 0.04) and np.all(goal <= high - 0.04):
            return goal
    raise RuntimeError("Failed to sample far goal")


def _layout_obstacles(
    layout: str,
    rng: np.random.Generator,
    start: np.ndarray,
    goal: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    idx: int,
) -> np.ndarray:
    direction, side, up, length = _orthonormal_frame(start, goal)
    center = start + 0.50 * (goal - start)

    if layout == "wall":
        k = [3, 4, 5][idx % 3]
        spacing = 0.095
        offsets = (np.arange(k) - (k - 1) / 2.0) * spacing
        axis = side if rng.random() < 0.75 else (side + 0.4 * up) / np.linalg.norm(side + 0.4 * up)
        obs = np.array([center + off * axis for off in offsets], dtype=float)
        return obs

    if layout == "u_shape":
        # 5-sphere concave U-pocket facing the robot along -direction.
        u_center = start + 0.55 * (goal - start)
        pts = [
            u_center,
            u_center + 0.095 * side,
            u_center - 0.095 * side,
            u_center + 0.120 * side - 0.075 * direction,
            u_center - 0.120 * side - 0.075 * direction,
        ]
        return np.array(pts, dtype=float)

    if layout == "narrow_passage":
        # 5-sphere barrier with a narrow offset gap (~0.25m center-to-center -> 0.17m clear slit).
        slit_sign = 1.0 if idx % 2 == 0 else -1.0
        slit_center = center + slit_sign * 0.09 * side
        pts = [
            slit_center + 0.125 * side,
            slit_center + 0.220 * side,
            slit_center - 0.125 * side,
            slit_center - 0.220 * side,
            slit_center + 0.155 * up,
        ]
        return np.array(pts, dtype=float)

    raise ValueError(f"Unknown structured layout: {layout}")


def generate_fixed_benchmark(
    out_path: Path = OUT_PATH, per_layout: int = 40, *,
    seed: int = DEFAULT_SEED, id_prefix: str = "", output: Path | None = None,
) -> dict:
    if per_layout <= 0:
        raise ValueError("per_layout must be positive")
    width = max(2, len(str(per_layout - 1)))
    out_path = Path(out_path if output is None else output)
    cfg = load_config(ALIGNED_CONFIG)
    env = PandaPaperLikeEnv(ALIGNED_CONFIG, config=cfg, evaluation=True)
    checker = MuJoCoArmChecker.from_config(ALIGNED_CONFIG, config=cfg)
    low = np.array(cfg["task"]["workspace_low"], dtype=float)
    high = np.array(cfg["task"]["workspace_high"], dtype=float)
    obs_margin = float(cfg["task"]["obstacle_radius"]) + 0.01
    min_robot_clear = float(cfg["task"].get("min_initial_robot_clearance", 0.08))

    scenes = []
    try:
        env.set_curriculum(1.0)
        q_start = np.array(cfg["control"]["reset_qpos"][:7], dtype=float)

        for layout_idx, layout in enumerate(["normal", "wall", "u_shape", "narrow_passage"]):
            rng = np.random.default_rng(seed + layout_idx * 1000)
            for i in range(per_layout):
                scene_id = f"{id_prefix}{layout}_{i:0{width}d}"
                scene_seed = seed + 10000 + layout_idx * 1000 + i

                if layout == "normal":
                    k = (i % 5) + 1
                    env.reset(seed=scene_seed, options={"num_obstacles": k, "blocked": False, "freeze_objects": True})
                    goal = env.goal_base.copy()
                    obs_pos = env.obstacle_base[:k].copy()
                    start_tcp = env.tcp.copy()
                else:
                    for _ in range(500):
                        goal = _sample_far_goal(rng, checker.fk_tcp(q_start), low, high)
                        obs_pos = _layout_obstacles(layout, rng, checker.fk_tcp(q_start), goal, low, high, i)
                        if np.any(obs_pos < low + obs_margin) or np.any(obs_pos > high - obs_margin):
                            continue
                        if float(np.min(np.linalg.norm(obs_pos - goal, axis=1))) < 0.14:
                            continue
                        env.reset(
                            seed=scene_seed,
                            options={
                                "num_obstacles": len(obs_pos),
                                "goal_position": goal,
                                "obstacle_positions": obs_pos,
                                "blocked": False,
                                "freeze_objects": True,
                                "allow_initial_collision": True,
                            },
                        )
                        if env._distances().min() < min_robot_clear:
                            continue
                        start_tcp = env.tcp.copy()
                        break
                    else:
                        raise RuntimeError(f"Could not sample valid scene for {scene_id}")

                checker.sync_obstacles(obs_pos)
                q_goal = checker.solve_ik(goal, q_start, safety_margin=0.005, seed=scene_seed)
                if q_goal is None:
                    solvable = False
                    rrt_ms = 0.0
                    min_clr = float("nan")
                    iters = 0
                else:
                    res = rrt_connect(
                        q_start, q_goal, checker,
                        max_iters=800, step_size=0.22, seg_step=0.04,
                        safety_margin=0.005, seed=scene_seed,
                    )
                    solvable = bool(res["success"])
                    rrt_ms = float(res["planning_time_ms"])
                    min_clr = float(res["min_link_clearance"])
                    iters = int(res["iterations"])

                scenes.append({
                    "scene_id": scene_id,
                    "layout": layout,
                    "seed": scene_seed,
                    "num_obstacles": int(len(obs_pos)),
                    "start_qpos": q_start.tolist(),
                    "start_tcp": start_tcp.tolist(),
                    "goal_position": goal.tolist(),
                    "obstacle_positions": obs_pos.tolist(),
                    "obstacle_radius": float(cfg["task"]["obstacle_radius"]),
                    "solvable": solvable,
                    "rrt_prescreen": {
                        "planning_time_ms": rrt_ms,
                        "min_link_clearance": None if np.isnan(min_clr) else min_clr,
                        "iterations": iters,
                    },
                })
    finally:
        env.close()

    summary = {}
    for layout in ["normal", "wall", "u_shape", "narrow_passage"]:
        sub = [s for s in scenes if s["layout"] == layout]
        summary[layout] = {
            "count": len(sub),
            "solvable_count": sum(s["solvable"] for s in sub),
            "solvable_rate": float(np.mean([s["solvable"] for s in sub])),
        }

    payload = {
        "benchmark_name": "guide2_stage1_fixed_dev160",
        "config": str(ALIGNED_CONFIG),
        "total_scenes": len(scenes),
        "summary_by_layout": summary,
        "scenes": scenes,
    }
    if seed != DEFAULT_SEED or id_prefix or per_layout != 40:
        if seed != DEFAULT_SEED or id_prefix:
            payload["benchmark_name"] = "guide2_fixed_heldout"
        payload.update(seed=seed, id_prefix=id_prefix, per_layout=per_layout)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--id-prefix", default="")
    parser.add_argument("--per-layout", type=int, default=40)
    parser.add_argument("--output", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.per_layout <= 0:
        parser.error("--per-layout must be positive")
    payload = generate_fixed_benchmark(seed=args.seed, id_prefix=args.id_prefix, output=args.output,
                                       per_layout=args.per_layout)
    print(json.dumps({"total_scenes": payload["total_scenes"], "summary_by_layout": payload["summary_by_layout"],
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
