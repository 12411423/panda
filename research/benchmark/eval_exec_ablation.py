"""Evaluate paired execution controllers with frozen SAC checkpoints on CPU."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import numpy as np

from sac_mujoco.config import ROOT, load_config

if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from research.planner.joint_path import extract_tcp_subgoals, segment_free
from sac_mujoco.envs.panda_hier import LAYOUTS, PandaHierEnv

HELDOUT_SCENES = ROOT / "runs/student1/stage3_exec_ablation/heldout_scenes_160.json"
ARCHIVE = ROOT / "results/stage2_overnight_20261207"
B0 = "B0_adaptive_actor"
ORIGINAL = "M4_exp4_orig"
DENSE_XYZ = "M4_exp4_dense_xyz"
SHIELD = "M4_exp4_safety_shield"
JOINT_RESIDUAL = "M4_exp4_joint_residual"
B3 = "B3_online_replan"
METHODS = (B0, ORIGINAL, DENSE_XYZ, SHIELD, JOINT_RESIDUAL, B3)
REGIMES = ("static", "dynamic")
HORIZON = 250
RRT_ITERS = 600
MAX_REPLANS = 4
JOINT_STEP = 0.04


class ExecutionAblationEnv(PandaHierEnv):
    """Select joint targets while letting the base environment advance physics."""

    def __init__(self, config_path: Path, method: str):
        cfg = load_config(config_path)
        cfg["task"]["max_episode_steps"] = HORIZON
        cfg["hierarchy"].update(eval_rrt_iters=RRT_ITERS, max_replans=MAX_REPLANS)
        if method == B3:
            # B3 replans on path invalidation in the control hook.
            cfg["hierarchy"]["planner_mode"] = "reachability"
        super().__init__(config_path, config=cfg, evaluation=True)
        if self.model.opt.timestep != 0.002 or cfg["physics"]["n_substeps"] != 10:
            raise ValueError("Ablation requires ten 2 ms physics substeps per action")
        self.method = method
        self.path_q: list[np.ndarray] = []
        self.path_index = 0
        self.path_goal = None
        self.planner_seeds: list[int] = []
        self._select_target = False
        self._original_plan = self.planner.plan
        self.planner.plan = self._plan_and_record

    def reset(self, *, seed=None, options=None):
        self._select_target = False
        self.planner_seeds.clear()
        return super().reset(seed=seed, options=options)

    def _plan_and_record(self, q, goal, obstacles, *, seed):
        self.planner_seeds.append(seed)
        plan = self._original_plan(q, goal, obstacles, seed=seed)
        if self.method in (DENSE_XYZ, JOINT_RESIDUAL, B3):
            self.path_q = plan["path_q"] if plan["feasible"] else []
            self.path_index = 0
            self.path_goal = self.checker.fk_tcp(self.path_q[-1]) if self.path_q else None
        return plan

    def _plan(self, is_replan=False):
        # All planners draw the next seed from the same per-scene RNG stream
        # after the native reset has sampled the object's motion phases.
        super()._plan(is_replan=is_replan)
        if self.method == DENSE_XYZ and self.path_q:
            points = extract_tcp_subgoals(self.path_q, self.checker, min_spacing=0.08)
            self.subgoal_queue = [*points[:-1], self.goal.copy()]
            self._activate_head()

    def step(self, action):
        self._select_target = self.method in (SHIELD, JOINT_RESIDUAL, B3)
        return super().step(action)

    def _objects_at(self, time):
        if self._select_target:
            self._select_target = False
            # Native IK has written its target. Replace only that target,
            # before the first substep advances the current obstacle snapshot.
            self._select_joint_target()
        super()._objects_at(time)

    def _safe_segment(self, q, target):
        return segment_free(q, target, self._collision, max_step=JOINT_STEP)

    def _collision(self, q):
        return self.checker.in_collision(q, safety_margin=self.planner.safety_margin)

    def _path_target(self, q):
        if not self.path_q:
            return None
        while (self.path_index < len(self.path_q) - 1
               and np.max(np.abs(self.path_q[self.path_index] - q)) <= JOINT_STEP / 2):
            self.path_index += 1
        delta = self.path_q[self.path_index] - q
        scale = max(1.0, np.max(np.abs(delta)) / JOINT_STEP)
        target = q + delta / scale
        return target if self._safe_segment(q, target) else None

    def _select_joint_target(self):
        obstacles = self.obstacles[:self.num_obstacles]
        self.checker.sync_obstacles(obstacles)
        q = self.data.qpos[self.qadr].copy()
        native_target = self.data.ctrl[self.arm_actuators].copy()
        if self.method == B3:
            target = self._online_path_target(q)
        else:
            target = None
            if self.method == JOINT_RESIDUAL and np.linalg.norm(self.goal - self.tcp) >= 0.12:
                target = self._path_target(q)
            if target is None and self._safe_segment(q, native_target):
                target = native_target
        self.data.ctrl[self.arm_actuators] = q if target is None else target

    def _online_path_target(self, q):
        target = None
        if self.path_goal is not None and np.linalg.norm(self.path_goal - self.goal) <= 0.05:
            target = self._path_target(q)
        if target is None and self.replan_count < MAX_REPLANS:
            self._plan(is_replan=True)
            self.replan_count += 1
            if self.path_goal is not None and np.linalg.norm(self.path_goal - self.goal) <= 0.05:
                target = self._path_target(q)
        return target


def _episode(env, actor, scene, regime):
    options = {key: scene[key] for key in ("layout", "goal_position", "obstacle_positions", "num_obstacles")}
    obs, _ = env.reset(seed=scene["seed"], options=dict(options, freeze_objects=regime == "static"))
    first_reach = first_clean_reach = None
    latencies = []
    for step in range(1, HORIZON + 1):
        start = perf_counter()
        action = np.zeros(3) if actor is None else actor.predict(obs, deterministic=True)[0]
        obs, _, terminated, truncated, info = env.step(action)
        latencies.append((perf_counter() - start) * 1000)
        if terminated or truncated != (step == HORIZON):
            raise RuntimeError(f"Unexpected end of episode at step {step}")
        if info["reached"] and first_reach is None:
            first_reach = step
        if info["reached"] and info["no_collision"] and first_clean_reach is None:
            first_clean_reach = step
    p50, p95 = np.percentile(latencies, (50, 95))
    record = dict(scene_id=scene["scene_id"], layout=scene["layout"], solvable=scene["solvable"],
                  steps=env.elapsed_steps, physics_time=info["physics_time"], reach=info["reached"],
                  success=info["is_success"], no_collision=info["no_collision"],
                  first_reach_step=first_reach, first_clean_reach_step=first_clean_reach,
                  final_distance=info["distance"], min_link_clearance=info["min_link_clearance"],
                  replan_count=info["replan_count"], planning_time_ms=info["planning_time_ms"],
                  plan_source=info["plan_source"], planner_seeds=env.planner_seeds.copy(),
                  step_latency_ms_p50=float(p50), step_latency_ms_p95=float(p95),
                  goal_pos=env.goal.tolist(), obstacle_pos=env.obstacles[:env.num_obstacles].tolist())
    return record, latencies


def _aggregate(episodes):
    records = [record for record, _ in episodes]
    clean_steps = [r["first_clean_reach_step"] for r in records if r["first_clean_reach_step"] is not None]
    pooled_latencies = [latency for _, latencies in episodes for latency in latencies]
    p50, p95 = np.percentile(pooled_latencies, (50, 95)) if pooled_latencies else (None, None)
    return dict(count=len(records),
                success_rate=mean(r["success"] for r in records) if records else None,
                reach_rate=mean(r["reach"] for r in records) if records else None,
                no_collision_rate=mean(r["no_collision"] for r in records) if records else None,
                first_clean_reach_step_mean=mean(clean_steps) if clean_steps else None,
                replan_count_mean=mean(r["replan_count"] for r in records) if records else None,
                planning_time_ms_mean=mean(r["planning_time_ms"] for r in records) if records else None,
                step_latency_ms_p50=float(p50) if p50 is not None else None,
                step_latency_ms_p95=float(p95) if p95 is not None else None)


def _summarize(episodes):
    groups = {"all_160": episodes,
              "known_solvable_blocked": [e for e in episodes if e[0]["layout"] != "normal" and e[0]["solvable"]]}
    for layout in LAYOUTS:
        groups[layout] = [e for e in episodes if e[0]["layout"] == layout]
        groups[f"{layout}_solvable"] = [e for e in groups[layout] if e[0]["solvable"]]
    return {name: _aggregate(group) for name, group in groups.items()}


def evaluate(scenes: Sequence[dict], *, regimes=REGIMES, methods=METHODS):
    from stable_baselines3 import SAC

    results = {regime: {} for regime in regimes}
    actors = {}
    for method in methods:
        archive = ARCHIVE / ("b0_adaptive" if method == B0 else "exp4_buf600k_static25")
        checkpoint = archive / "sac_panda_best.zip"
        if method != B3 and checkpoint not in actors:
            actors[checkpoint] = SAC.load(checkpoint, device="cpu")
        actor = None if method == B3 else actors[checkpoint]
        with ExecutionAblationEnv(archive / "effective_config.yaml", method) as env:
            for regime in regimes:
                episodes = [_episode(env, actor, scene, regime) for scene in scenes]
                results[regime][method] = dict(summary=_summarize(episodes),
                                               episodes=[record for record, _ in episodes])
    return results


def _selection(parser, value, options):
    names = tuple(name.strip() for name in value.split(","))
    if len(set(names)) != len(names) or any(name not in options for name in names):
        parser.error(f"Expected unique comma-separated names from {', '.join(options)}")
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, default=HELDOUT_SCENES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--regimes", default=",".join(REGIMES))
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    regimes = _selection(parser, args.regimes, REGIMES)
    methods = _selection(parser, args.methods, METHODS)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    scenes = json.loads(args.scenes.read_text())["scenes"][:args.limit]
    results = evaluate(scenes, regimes=regimes, methods=methods)
    payload = dict(scenes_file=str(args.scenes), horizon_steps=HORIZON, control_dt=0.02,
                   physics_timestep=0.002, rrt_iters=RRT_ITERS, max_replans=MAX_REPLANS,
                   results=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
