"""Evaluate the frozen Route B controllers on paired scenes at four motion speeds."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import numpy as np

from sac_mujoco.config import ROOT, load_config

if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from research.benchmark.eval_exec_ablation import (
    ARCHIVE, B3, HELDOUT_SCENES, HORIZON, JOINT_STEP, MAX_REPLANS, ORIGINAL, RRT_ITERS, SHIELD,
    _selection,
)
from research.benchmark.eval_routeB_diag import SpeedScaledAblationEnv
from sac_mujoco.envs.panda_hier import LAYOUTS, PandaHierEnv

ROUTE_B_ARCHIVE = ROOT / "results/stage4_route_ab_20261213"
SPEEDS = ("0x", "1x", "2x", "4x")
DEADLINE_MS = 20.0
MIN_NOMINAL_STEP = 0.01
B0_ARCHIVE = ROUTE_B_ARCHIVE / "b0_adaptive_61d"
B1_ARCHIVE = ROUTE_B_ARCHIVE / "routeB1_obs61d"
B2_ARCHIVE = ROUTE_B_ARCHIVE / "routeB2_joint_res7d"
METHODS = {
    "B3_online": (ARCHIVE / "exp4_buf600k_static25", "B3"),
    "B0_61D_raw": (B0_ARCHIVE, "raw"),
    "B0_61D_H8": (B0_ARCHIVE, "H8"),
    "B1_raw": (B1_ARCHIVE, "raw"),
    "B1_shield": (B1_ARCHIVE, "shield"),
    "B1_H8": (B1_ARCHIVE, "H8"),
    "B1_H8_cap04": (B1_ARCHIVE, "H8_cap04"),
    "B2_res000": (B2_ARCHIVE, "b2_res000"),
    "B2_res015": (B2_ARCHIVE, "b2_res015"),
    "B2_res015_shield": (B2_ARCHIVE, "b2_res015_shield"),
    "B2_res040": (B2_ARCHIVE, "b2_res040"),
}
RESIDUAL_MODES = {
    "b2_res000": (0.0, False),
    "b2_res015": (0.015, False),
    "b2_res015_shield": (0.015, True),
    "b2_res040": (0.04, False),
}


class CappedHandoffEnv(SpeedScaledAblationEnv):
    def reset(self, **kwargs):
        self.max_joint_target_delta_rad = 0.0
        return super().reset(**kwargs)

    def _select_joint_target(self):
        q = self.data.qpos[self.qadr].copy()
        delta = self.data.ctrl[self.arm_actuators] - q
        self.data.ctrl[self.arm_actuators] = q + delta / max(1.0, np.max(np.abs(delta)) / JOINT_STEP)
        super()._select_joint_target()
        self.max_joint_target_delta_rad = max(
            self.max_joint_target_delta_rad, float(np.max(np.abs(self.data.ctrl[self.arm_actuators] - q)))
        )


class ObservedResidualEnv(PandaHierEnv):
    """Observe the native nominal command after validation and before the final shield."""

    def __init__(self, config_path, config):
        super().__init__(config_path, config=config, evaluation=True)
        self.planner_seeds = []
        self._native_plan = self.planner.plan
        self.planner.plan = self._record_plan
        self._observing_command = False

    def _record_plan(self, q, goal, obstacles, *, seed):
        self.planner_seeds.append(seed)
        return self._native_plan(q, goal, obstacles, seed=seed)

    def reset(self, **kwargs):
        self.planner_seeds.clear()
        return super().reset(**kwargs)

    def step(self, action):
        self.valid_nominal = None
        self._candidate = None
        self._observing_command = True
        return super().step(action)

    def _nominal_joint_delta(self, q_curr):
        delta, has_path = super()._nominal_joint_delta(q_curr)
        if self._observing_command:
            self.valid_nominal = None
            # The next native segment check concerns this candidate only when the goal gate passes.
            self._candidate = (
                delta if has_path and self.path_goal is not None
                and np.linalg.norm(self.path_goal - self.goal) <= 0.05 else None
            )
        return delta, has_path

    def _segment_is_safe(self, q_curr, q_next, obstacles):
        safe = super()._segment_is_safe(q_curr, q_next, obstacles)
        if self._observing_command and self._candidate is not None:
            self.valid_nominal = self._candidate if safe else None
            self._candidate = None
        return safe

    def _objects_at(self, time):
        self._observing_command = False
        super()._objects_at(time)


class DirectObservationActor:
    def __init__(self, actor):
        self.actor = actor

    def predict(self, obs, *, deterministic):
        obs = obs.copy()
        obs[12:15] = obs[6:9]
        if len(obs) == 61:
            obs[-1] = 1.0
        return self.actor.predict(obs, deterministic=deterministic)


def _environment(config_path, config, speed, mode, residual_scale, safety_shield):
    frequency_multiplier = int(speed[:-1])
    joint_residual = config["hierarchy"].get("control_mode") == "joint_residual_7d"
    if mode.startswith("b2_res") or (mode == "raw" and joint_residual):
        if not joint_residual:
            raise ValueError("Joint residual evaluation requires joint_residual_7d")
        config = load_config(config_path)
        config["task"]["max_episode_steps"] = HORIZON
        for key in ("goal_motion_frequency", "obstacle_motion_frequency"):
            config["task"][key] *= frequency_multiplier
        hierarchy = config["hierarchy"]
        hierarchy.update(eval_rrt_iters=RRT_ITERS, max_replans=MAX_REPLANS)
        if residual_scale is not None:
            hierarchy["residual_scale"] = residual_scale
        if safety_shield is not None:
            hierarchy["safety_shield"] = safety_shield
        return ObservedResidualEnv(config_path, config)
    if joint_residual:
        raise ValueError(f"{mode} requires Cartesian control")
    method = {"B3": B3, "shield": SHIELD}.get(mode, ORIGINAL)
    handoff = "8cm" if mode in ("H8", "H8_cap04") else "none"
    env_class = CappedHandoffEnv if mode == "H8_cap04" else SpeedScaledAblationEnv
    return env_class(config_path, method, speed_mult=frequency_multiplier, handoff_mode=handoff)


def _latency_stats(latencies):
    if not len(latencies):
        return dict.fromkeys(("step_latency_ms_p50", "step_latency_ms_p95", "step_latency_ms_p99",
                              "step_latency_ms_max", "deadline_20ms_miss_rate"))
    p50, p95, p99 = np.percentile(latencies, (50, 95, 99))
    return dict(step_latency_ms_p50=float(p50), step_latency_ms_p95=float(p95),
                step_latency_ms_p99=float(p99), step_latency_ms_max=float(np.max(latencies)),
                deadline_20ms_miss_rate=float(np.mean(np.asarray(latencies) > DEADLINE_MS)))


def _projection_stats(projections):
    return dict(residual_projection_step_count=len(projections),
                residual_cancel_rate=float(np.mean(projections < 0)) if len(projections) else None,
                residual_full_cancel_rate=float(np.mean(projections <= -1)) if len(projections) else None,
                residual_proj_ratio_mean=float(np.mean(projections)) if len(projections) else None)


def _episode(env, actor, scene, *, freeze_objects):
    options = {k: scene[k] for k in ("layout", "goal_position", "obstacle_positions", "num_obstacles")}
    obs, info = env.reset(seed=scene["seed"], options=dict(options, freeze_objects=freeze_objects))
    init_planning_time = info["planning_time_ms"]
    first_reach = first_clean_reach = None
    latencies = np.empty(HORIZON)
    projections = []
    residual = isinstance(env, ObservedResidualEnv)
    zero_action = np.zeros(env.action_space.shape)
    for step in range(1, HORIZON + 1):
        start = perf_counter()
        action = zero_action if actor is None else actor.predict(obs, deterministic=True)[0]
        obs, _, terminated, truncated, info = env.step(action)
        latencies[step - 1] = (perf_counter() - start) * 1000
        if terminated or truncated != (step == HORIZON):
            raise RuntimeError(f"Unexpected episode end flags at step {step}")
        if info["reached"] and first_reach is None:
            first_reach = step
            if info["no_collision"]:
                first_clean_reach = step
        if residual and first_reach is None and env.valid_nominal is not None:
            nominal = env.valid_nominal
            if np.max(np.abs(nominal)) >= MIN_NOMINAL_STEP:
                delta = env.residual_scale * np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
                projections.append(float(np.dot(delta, nominal) / np.dot(nominal, nominal)))

    record = dict(scene_id=scene["scene_id"], layout=scene["layout"], solvable=scene["solvable"],
                  seed=scene["seed"], steps=env.elapsed_steps, physics_time=info["physics_time"],
                  reach=info["reached"], success=info["is_success"], no_collision=info["no_collision"],
                  first_reach_step=first_reach, first_clean_reach_step=first_clean_reach,
                  clean_reach_ever=first_clean_reach is not None,
                  post_reach_collision=first_clean_reach is not None and not info["no_collision"],
                  init_planning_time_ms=init_planning_time, replan_count=info["replan_count"],
                  planning_time_ms=info["planning_time_ms"], plan_source=info["plan_source"],
                  planner_seeds=env.planner_seeds.copy(), final_distance=info["distance"],
                  min_link_clearance=info["min_link_clearance"], goal_pos=env.goal.tolist(),
                  obstacle_pos=env.obstacles[:env.num_obstacles].tolist(), **_latency_stats(latencies))
    if isinstance(env, CappedHandoffEnv):
        record["max_joint_target_delta_rad"] = env.max_joint_target_delta_rad
    projections = np.asarray(projections)
    if residual:
        record.update(_projection_stats(projections))
    return record, latencies, projections


def _aggregate(episodes, *, residual):
    records = [row for row, _, _ in episodes]

    def average(key):
        values = [row[key] for row in records if row[key] is not None]
        return mean(values) if values else None

    latencies = np.concatenate([latency for _, latency, _ in episodes]) if episodes else []
    summary = dict(count=len(records), success_rate=average("success"), reach_rate=average("reach"),
                   no_collision_rate=average("no_collision"), clean_reach_ever_rate=average("clean_reach_ever"),
                   post_reach_collision_count=sum(row["post_reach_collision"] for row in records),
                   first_clean_reach_step_mean=average("first_clean_reach_step"),
                   replan_count_mean=average("replan_count"), planning_time_ms_mean=average("planning_time_ms"),
                   init_planning_time_ms_mean=average("init_planning_time_ms"),
                   episodes_with_20ms_miss_rate=mean(row["step_latency_ms_max"] > DEADLINE_MS for row in records)
                   if records else None, **_latency_stats(latencies))
    if residual:
        projections = np.concatenate([ratio for _, _, ratio in episodes]) if episodes else np.empty(0)
        summary.update(_projection_stats(projections))
    return summary


def _summarize(episodes, *, residual):
    groups = {"all_160": episodes, "known_solvable_blocked": [
        e for e in episodes if e[0]["layout"] != "normal" and e[0]["solvable"]
    ]}
    for layout in LAYOUTS:
        groups[layout] = [e for e in episodes if e[0]["layout"] == layout]
        groups[f"{layout}_solvable"] = [e for e in groups[layout] if e[0]["solvable"]]
    return {key: _aggregate(group, residual=residual) for key, group in groups.items()}


def load_actor(checkpoint):
    from stable_baselines3 import SAC

    return SAC.load(checkpoint, device="cpu")


def default_heldout_path():
    if HELDOUT_SCENES.is_file():
        return HELDOUT_SCENES
    return ROOT / "results/stage3_exec_ablation/heldout_scenes_160.json"


def evaluate_custom_checkpoint(checkpoint, config_path, scenes, speeds=SPEEDS, mode="raw", *,
                               residual_scale=None, safety_shield=None, actor=None):
    """Return speed-keyed results for a checkpoint. Pass a loaded actor to reuse it between modes."""
    config_path = Path(config_path)
    config = load_config(config_path)
    speeds = tuple(speeds)
    scenes = tuple(scenes)
    if not scenes:
        raise ValueError("Expected at least one scene")
    if not speeds or len(set(speeds)) != len(speeds) or not set(speeds) <= set(SPEEDS):
        raise ValueError(f"Expected unique speeds from {', '.join(SPEEDS)}")
    if mode not in ("raw", "shield", "H8", "H8_cap04", "B3", "b2_res", *RESIDUAL_MODES):
        raise ValueError(f"Unknown evaluation mode: {mode}")
    if mode in RESIDUAL_MODES:
        residual_scale, safety_shield = RESIDUAL_MODES[mode]
    elif mode != "b2_res" and (residual_scale is not None or safety_shield is not None):
        raise ValueError("Use b2_res for custom residual overrides")
    if residual_scale is not None and (not np.isfinite(residual_scale) or residual_scale < 0):
        raise ValueError("residual_scale must be finite and nonnegative")
    if mode == "B3" or (mode.startswith("b2_res") and residual_scale == 0):
        actor = None
    elif actor is None:
        actor = load_actor(checkpoint)
    direct_observation = mode in ("H8", "H8_cap04") and config["hierarchy"]["planner_mode"] == "none"
    if direct_observation:
        actor = DirectObservationActor(actor)

    results = {}
    for speed in speeds:
        with _environment(config_path, config, speed, mode, residual_scale, safety_shield) as env:
            if env.model.opt.timestep != 0.002 or env.config["physics"]["n_substeps"] != 10:
                raise ValueError("Formal evaluation requires ten 2 ms substeps per action")
            episodes = [_episode(env, actor, scene, freeze_objects=speed == "0x") for scene in scenes]
            is_residual = isinstance(env, ObservedResidualEnv)
            params = dict(mode=mode, checkpoint=str(checkpoint) if checkpoint is not None else None,
                          config_path=str(config_path), config=env.config, motion_multiplier=int(speed[:-1]),
                          freeze_objects=speed == "0x", direct_observation=direct_observation,
                          handoff_distance_m=0.08 if mode in ("H8", "H8_cap04") else None,
                          safety_shield=env.safety_shield if is_residual else mode in ("shield", "H8", "H8_cap04"),
                          actor_joint_step_cap_rad=JOINT_STEP if mode == "H8_cap04" else None,
                          residual_scale=env.residual_scale if is_residual else None, actor_used=actor is not None)
            results[speed] = dict(parameters=params, summary=_summarize(episodes, residual=is_residual),
                                  episodes=[row for row, _, _ in episodes])
    return results


def make_report(scenes_path, results):
    return dict(scenes_file=str(scenes_path), scenes_sha256=sha256(Path(scenes_path).read_bytes()).hexdigest(),
                speeds=list(results), methods=list(next(iter(results.values()))),
                horizon_steps=HORIZON, control_dt=0.02, physics_timestep=0.002, physics_substeps=10,
                rrt_iters=RRT_ITERS, max_replans=MAX_REPLANS, path_joint_step_rad=JOINT_STEP,
                deadline_ms=DEADLINE_MS, step_latency_scope="CPU action selection and environment step, excluding reset",
                residual_min_nominal_step_rad=MIN_NOMINAL_STEP,
                residual_projection_scope="Valid nominal command before joint clipping or shield, before first reach",
                results=results)


def evaluate(scenes, *, speeds=SPEEDS, methods=tuple(METHODS)):
    scenes = tuple(scenes)
    speeds = tuple(speeds)
    results = {speed: {} for speed in speeds}
    actors = {}
    for method in methods:
        directory, mode = METHODS[method]
        checkpoint = None if mode == "B3" else directory / "sac_panda_best.zip"
        if checkpoint is not None and mode != "b2_res000" and checkpoint not in actors:
            actors[checkpoint] = load_actor(checkpoint)
        evaluated = evaluate_custom_checkpoint(checkpoint, directory / "effective_config.yaml",
                                               scenes, speeds, mode, actor=actors.get(checkpoint))
        for speed, record in evaluated.items():
            results[speed][method] = record
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, default=default_heldout_path())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speeds", default=",".join(SPEEDS))
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    speeds = _selection(parser, args.speeds, SPEEDS)
    methods = _selection(parser, args.methods, METHODS)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    scenes = json.loads(args.scenes.read_text())["scenes"][:args.limit]
    if not scenes:
        parser.error("Expected at least one scene")
    report = make_report(args.scenes, evaluate(scenes, speeds=speeds, methods=methods))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
