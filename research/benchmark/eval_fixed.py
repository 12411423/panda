"""Unified evaluation of B0, B1, and B3 (RRT-Connect + MuJoCo servo) on fixed_scenes_dev160.json."""
from __future__ import annotations

import json
from pathlib import Path
import time

import mujoco
import numpy as np
from stable_baselines3 import SAC

from research.common.obs45 import with_subgoal_obs45
from research.planner.joint_path import MuJoCoArmChecker
from research.planner.reachability import ReachabilitySubgoalPlanner
from research.planner.waypoint import fixed_side_waypoint
from sac_mujoco.config import ROOT, load_config
from sac_mujoco.envs.panda_paper_like import PandaPaperLikeEnv

SCENES_PATH = ROOT / "runs/student1/stage1_planner/fixed_scenes_dev160.json"
OUT_PATH = ROOT / "runs/student1/stage1_planner/baseline_bench.json"
ALIGNED_CONFIG = ROOT / "configs/panda_v14_aligned.yaml"
B0_CKPT = ROOT / "runs/baseline_20261125_1700/b0_no_waypoint_600k/sac_seed0/sac_panda.zip"
B1_CKPT = ROOT / "runs/baseline_20261125_1700/b1_waypoint_600k/sac_seed0/sac_panda.zip"


def _eval_sac_policy(name: str, model: SAC, env: PandaPaperLikeEnv, scenes: list[dict], *, use_fixed_waypoint: bool) -> list[dict]:
    cfg = env.config
    low = cfg["task"]["workspace_low"]
    high = cfg["task"]["workspace_high"]
    wp_tol = float(cfg["task"]["waypoint_tolerance"])
    wp_clear = float(cfg["curriculum"]["waypoint_clearance"])
    records = []

    for sc in scenes:
        obs, _ = env.reset(
            seed=sc["seed"],
            options={
                "num_obstacles": sc["num_obstacles"],
                "goal_position": sc["goal_position"],
                "obstacle_positions": sc["obstacle_positions"],
                "blocked": False,
                "freeze_objects": True,
            },
        )
        is_occ = sc["layout"] != "normal"
        wp = None
        if use_fixed_waypoint and is_occ:
            wp = fixed_side_waypoint(
                env.tcp, sc["goal_position"], sc["obstacle_positions"], low, high,
                waypoint_clearance=wp_clear, side_sign=1.0,
            )
            obs = with_subgoal_obs45(obs, wp)

        done = False
        min_clr = float(env._distances().min()) if sc["num_obstacles"] else float("inf")
        replan_count = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            if info["min_distance"] is not None:
                min_clr = min(min_clr, float(info["min_distance"]))
            if wp is not None:
                if float(np.linalg.norm(wp - env.tcp)) <= wp_tol:
                    wp = None
                    replan_count += 1
                    obs = with_subgoal_obs45(obs, None)
                else:
                    obs = with_subgoal_obs45(obs, wp)
            done = term or trunc

        records.append({
            "scene_id": sc["scene_id"],
            "layout": sc["layout"],
            "solvable": sc["solvable"],
            "reach": bool(info["reached"]),
            "no_collision": bool(info["no_collision"]),
            "success": bool(info["is_success"]),
            "replan_count": replan_count,
            "planning_time_ms": 0.0,
            "min_link_clearance": min_clr,
            "final_distance": float(info["distance"]),
        })
    return records


def _eval_b3_rrt_servo(env: PandaPaperLikeEnv, planner: ReachabilitySubgoalPlanner, scenes: list[dict]) -> list[dict]:
    cfg = env.config
    n_substeps = int(cfg["physics"]["n_substeps"])
    max_steps = int(cfg["task"]["max_episode_steps"])
    reach_tol = float(cfg["task"]["success_tolerance"])
    records = []

    for sc in scenes:
        env.reset(
            seed=sc["seed"],
            options={
                "num_obstacles": sc["num_obstacles"],
                "goal_position": sc["goal_position"],
                "obstacle_positions": sc["obstacle_positions"],
                "blocked": False,
                "freeze_objects": True,
            },
        )
        q_now = env.data.qpos[env.qadr].copy()
        plan = planner.plan(q_now, sc["goal_position"], sc["obstacle_positions"], seed=sc["seed"])

        reached = False
        ever_collision = False
        min_clr = float(env._distances().min()) if sc["num_obstacles"] else float("inf")

        if plan["feasible"] and plan["path_q"]:
            traj = []
            path_q = plan["path_q"]
            for idx in range(len(path_q) - 1):
                q0, q1 = path_q[idx], path_q[idx + 1]
                n = max(1, int(np.ceil(float(np.max(np.abs(q1 - q0))) / 0.04)))
                for u in np.linspace(0.0, 1.0, n, endpoint=False):
                    traj.append((1.0 - u) * q0 + u * q1)
            traj.append(path_q[-1])

            for step_idx in range(max_steps):
                q_cmd = traj[min(step_idx, len(traj) - 1)]
                env.data.ctrl[env.arm_actuators] = q_cmd
                env.data.ctrl[env.gripper] = cfg["control"]["gripper_ctrl"]
                step_coll = False
                for _ in range(n_substeps):
                    mujoco.mj_step(env.model, env.data)
                    mujoco.mj_forward(env.model, env.data)
                    step_coll = step_coll or env._native_collision()
                ever_collision = ever_collision or step_coll
                dists = env._distances()
                if dists.size:
                    min_clr = min(min_clr, float(dists.min()))
                d_goal = float(np.linalg.norm(env.goal - env.tcp))
                reached = reached or (d_goal <= reach_tol)
                if step_idx >= len(traj) - 1 and d_goal <= 0.05:
                    break
            final_d = float(np.linalg.norm(env.goal - env.tcp))
        else:
            final_d = float(np.linalg.norm(env.goal - env.tcp))

        records.append({
            "scene_id": sc["scene_id"],
            "layout": sc["layout"],
            "solvable": sc["solvable"],
            "reach": reached,
            "no_collision": not ever_collision,
            "success": bool(reached and not ever_collision),
            "replan_count": max(0, len(plan["subgoal_queue"]) - 1) if plan["feasible"] else 0,
            "planning_time_ms": float(plan["planning_time_ms"]),
            "min_link_clearance": min_clr,
            "final_distance": final_d,
            "plan_source": plan["source"],
        })
    return records


def _aggregate(records: list[dict]) -> dict:
    if not records:
        return {}
    occ_solv = [r for r in records if r["layout"] != "normal" and r["solvable"]]
    return {
        "count": len(records),
        "reach_rate": float(np.mean([r["reach"] for r in records])),
        "no_collision_rate": float(np.mean([r["no_collision"] for r in records])),
        "success_rate": float(np.mean([r["success"] for r in records])),
        "blocked_success": float(np.mean([r["success"] for r in occ_solv])) if occ_solv else None,
        "replan_count_mean": float(np.mean([r["replan_count"] for r in records])),
        "planning_time_ms_mean": float(np.mean([r["planning_time_ms"] for r in records])),
        "min_link_clearance_mean": float(np.mean([r["min_link_clearance"] for r in records if np.isfinite(r["min_link_clearance"])])),
    }


def _summarize(records: list[dict]) -> dict:
    out = {"all_160": _aggregate(records)}
    for layout in ["normal", "wall", "u_shape", "narrow_passage"]:
        sub = [r for r in records if r["layout"] == layout]
        out[layout] = _aggregate(sub)
        solv = [r for r in sub if r["solvable"]]
        if solv:
            out[f"{layout}_solvable"] = _aggregate(solv)
    occ_solv = [r for r in records if r["layout"] != "normal" and r["solvable"]]
    out["known_solvable_blocked"] = _aggregate(occ_solv)
    return out


def main() -> None:
    t0 = time.perf_counter()
    payload = json.loads(SCENES_PATH.read_text())
    scenes = payload["scenes"]
    cfg = load_config(ALIGNED_CONFIG)
    env = PandaPaperLikeEnv(ALIGNED_CONFIG, config=cfg, evaluation=True)
    checker = MuJoCoArmChecker.from_config(ALIGNED_CONFIG, config=cfg)
    planner = ReachabilitySubgoalPlanner(
        checker, cfg["task"]["workspace_low"], cfg["task"]["workspace_high"],
        obs_radius=cfg["task"]["obstacle_radius"], clearance=0.07, safety_margin=0.005, rrt_iters=600,
    )

    try:
        env.set_curriculum(1.0)
        b0 = SAC.load(B0_CKPT, device="cpu")
        b1 = SAC.load(B1_CKPT, device="cpu")
        b0_rec = _eval_sac_policy("B0", b0, env, scenes, use_fixed_waypoint=False)
        b1_rec = _eval_sac_policy("B1", b1, env, scenes, use_fixed_waypoint=True)
        b3_rec = _eval_b3_rrt_servo(env, planner, scenes)
    finally:
        env.close()

    report = {
        "scenes_file": str(SCENES_PATH),
        "elapsed_seconds": time.perf_counter() - t0,
        "methods": {
            "B0_no_waypoint_600k": {"summary": _summarize(b0_rec), "episodes": b0_rec},
            "B1_fixed_waypoint_600k": {"summary": _summarize(b1_rec), "episodes": b1_rec},
            "B3_rrt_connect_servo": {"summary": _summarize(b3_rec), "episodes": b3_rec},
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")

    compact = {m: v["summary"] for m, v in report["methods"].items()}
    print(json.dumps({"elapsed_seconds": round(report["elapsed_seconds"], 2), "summary": compact}, indent=2))


if __name__ == "__main__":
    main()
