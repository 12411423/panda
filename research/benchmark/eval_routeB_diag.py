"""Zero-training CPU diagnostics: 1x/2x/4x dynamic speed stress test + unified terminal handoff ablation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from sac_mujoco.config import ROOT, load_config

if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from research.benchmark.eval_exec_ablation import (
    ARCHIVE,
    B0,
    B3,
    HORIZON,
    JOINT_STEP,
    MAX_REPLANS,
    ORIGINAL,
    RRT_ITERS,
    SHIELD,
    ExecutionAblationEnv,
    _aggregate,
    _episode,
    _summarize,
)
from research.planner.joint_path import segment_free
from sac_mujoco.envs.panda_hier import LAYOUTS

HELDOUT_SCENES = ROOT / "runs/student1/stage3_exec_ablation/heldout_scenes_160.json"


class SpeedScaledAblationEnv(ExecutionAblationEnv):
    """ExecutionAblationEnv with configurable motion frequency multiplier and terminal handoff policy."""

    def __init__(self, config_path: Path, method: str, *, speed_mult: float = 1.0, handoff_mode: str = "none"):
        cfg = load_config(config_path)
        cfg["task"]["max_episode_steps"] = HORIZON
        cfg["task"]["goal_motion_frequency"] = float(cfg["task"]["goal_motion_frequency"]) * speed_mult
        cfg["task"]["obstacle_motion_frequency"] = float(cfg["task"]["obstacle_motion_frequency"]) * speed_mult
        cfg["hierarchy"].update(eval_rrt_iters=RRT_ITERS, max_replans=MAX_REPLANS)
        if method == B3 or handoff_mode != "none":
            cfg["hierarchy"]["planner_mode"] = "reachability"
        super(ExecutionAblationEnv, self).__init__(config_path, config=cfg, evaluation=True)
        self.method = method
        self.handoff_mode = handoff_mode
        self.path_q = []
        self.path_index = 0
        self.path_goal = None
        self.planner_seeds = []
        self._select_target = False
        self._original_plan = self.planner.plan
        self.planner.plan = self._plan_and_record

    def _plan_and_record(self, q, goal, obstacles, *, seed):
        self.planner_seeds.append(seed)
        plan = self._original_plan(q, goal, obstacles, seed=seed)
        if self.method == B3 or self.handoff_mode != "none":
            self.path_q = plan["path_q"] if plan["feasible"] else []
            self.path_index = 0
            self.path_goal = self.checker.fk_tcp(self.path_q[-1]) if self.path_q else None
        return plan

    def step(self, action):
        self._select_target = self.method in (SHIELD, B3) or self.handoff_mode != "none"
        return super(ExecutionAblationEnv, self).step(action)

    def _select_joint_target(self):
        obstacles = self.obstacles[:self.num_obstacles]
        self.checker.sync_obstacles(obstacles)
        q = self.data.qpos[self.qadr].copy()
        native_target = self.data.ctrl[self.arm_actuators].copy()
        if self.handoff_mode != "none":
            dist = float(np.linalg.norm(self.goal - self.tcp))
            at_end = bool(self.path_q) and self.path_index >= len(self.path_q) - 1 and np.max(np.abs(self.path_q[-1] - q)) <= JOINT_STEP
            hand_to_actor = (
                (self.handoff_mode == "12cm" and dist < 0.12)
                or (self.handoff_mode == "8cm" and dist < 0.08)
                or (self.handoff_mode == "path_end" and at_end)
            )
            target = None
            if not hand_to_actor:
                target = self._online_path_target(q)
            if target is None and self._safe_segment(q, native_target):
                target = native_target
            self.data.ctrl[self.arm_actuators] = q if target is None else target
            return
        super()._select_joint_target()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=Path, default=HELDOUT_SCENES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    from stable_baselines3 import SAC

    scenes = json.loads(args.scenes.read_text())["scenes"][:args.limit]
    b0_dir = ARCHIVE / "b0_adaptive"
    m4_dir = ARCHIVE / "exp4_buf600k_static25"
    b0_actor = SAC.load(b0_dir / "sac_panda_best.zip", device="cpu")
    m4_actor = SAC.load(m4_dir / "sac_panda_best.zip", device="cpu")

    speed_results = {}
    for mult in (1.0, 2.0, 4.0):
        tag = f"{int(mult)}x"
        speed_results[tag] = {}
        for name, cfg_path, method, actor in [
            (B0, b0_dir / "effective_config.yaml", B0, b0_actor),
            (ORIGINAL, m4_dir / "effective_config.yaml", ORIGINAL, m4_actor),
            (SHIELD, m4_dir / "effective_config.yaml", SHIELD, m4_actor),
            (B3, m4_dir / "effective_config.yaml", B3, None),
        ]:
            with SpeedScaledAblationEnv(cfg_path, method, speed_mult=mult) as env:
                eps = [_episode(env, actor, s, "dynamic") for s in scenes]
                speed_results[tag][name] = _summarize(eps)
                s_all = speed_results[tag][name]["all_160"]
                s_ksb = speed_results[tag][name]["known_solvable_blocked"]
                print(f"[speed {tag}] {name:22s}: all160={s_all['success_rate']:.3f} (nc={s_all['no_collision_rate']:.3f}) ksb={s_ksb['success_rate']:.3f} (nc={s_ksb['no_collision_rate']:.3f}) rep={s_all['replan_count_mean']:.2f}", flush=True)

    handoff_results = {}
    for mode in ("full_joint", "12cm", "8cm", "path_end"):
        with SpeedScaledAblationEnv(
            m4_dir / "effective_config.yaml",
            B3 if mode == "full_joint" else ORIGINAL,
            speed_mult=1.0,
            handoff_mode="none" if mode == "full_joint" else mode,
        ) as env:
            actor = None if mode == "full_joint" else m4_actor
            eps = [_episode(env, actor, s, "dynamic") for s in scenes]
            handoff_results[mode] = _summarize(eps)
            s_all = handoff_results[mode]["all_160"]
            s_ksb = handoff_results[mode]["known_solvable_blocked"]
            print(f"[handoff 1x] {mode:12s}: all160={s_all['success_rate']:.3f} (nc={s_all['no_collision_rate']:.3f}) ksb={s_ksb['success_rate']:.3f} (nc={s_ksb['no_collision_rate']:.3f}) rep={s_all['replan_count_mean']:.2f}", flush=True)

    payload = {"scenes_file": str(args.scenes), "speed_sweep": speed_results, "handoff_sweep_1x": handoff_results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print("ROUTE_B_DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
