"""Goal-conditioned SAC on the original Panda control and collision contract."""
from __future__ import annotations

from time import perf_counter

import gymnasium as gym
import numpy as np

from research.planner.joint_path import MuJoCoArmChecker
from research.planner.reachability import ReachabilitySubgoalPlanner
from research.planner.stagnation import ProgressMonitor
from research.planner.waypoint import _orthonormal_frame, generate_candidate_waypoints, is_line_blocked
from sac_mujoco.config import ROOT
from sac_mujoco.envs.panda_paper_like import PandaPaperLikeEnv
from sac_mujoco.rewards import compute_reward

HIER_CONFIG = ROOT / "configs/panda_hier.yaml"
PLANNER_MODES = ("geometric", "reachability", "reachability_stagnation")
LAYOUTS = ("normal", "wall", "u_shape", "narrow_passage")


class PandaHierEnv(PandaPaperLikeEnv):
    def __init__(self, config_path=HIER_CONFIG, **kwargs):
        super().__init__(config_path, **kwargs)
        self.hierarchy = self.config["hierarchy"]
        self.stages = self.config["curriculum"]["hierarchy_stages"]
        for stage in self.stages:
            near, far = stage["target_radius"]
            if not (0 < near <= far and 1 <= stage["max_obstacles"] <= 5
                    and 0 <= stage["occluded_probability"] <= 1):
                raise ValueError("Invalid hierarchy stage geometry or probability")
            layouts = stage["occluded_layouts"]
            if set(layouts) - set(LAYOUTS[1:]) or (stage["occluded_probability"] and not layouts):
                raise ValueError("Invalid occluded layouts in hierarchy stage")
            if stage["max_obstacles"] < 5 and any(name != "wall" for name in layouts):
                raise ValueError("U-shaped and narrow passage stages require five obstacle slots")
        self.planner_mode = self.hierarchy["planner_mode"]
        if self.planner_mode not in PLANNER_MODES:
            raise ValueError(f"Unknown planner mode: {self.planner_mode}")
        task = self.config["task"]
        if task["success_tolerance"] != 0.10:
            raise ValueError("Hierarchical episode success requires success_tolerance = 0.10")
        self.checker = MuJoCoArmChecker(self.model)
        self.start_tcp = self.checker.fk_tcp(self.config["control"]["reset_qpos"][:7])
        iterations = "eval_rrt_iters" if self.evaluation else "rrt_iters"
        self.planner = ReachabilitySubgoalPlanner(
            self.checker, task["workspace_low"], task["workspace_high"],
            obs_radius=task["obstacle_radius"], safety_margin=self.hierarchy["safety_margin"],
            rrt_iters=self.hierarchy[iterations],
        )
        self.progress_monitor = ProgressMonitor(
            self.hierarchy["stagnation_window"], self.hierarchy["stagnation_min_progress"],
            self.hierarchy["stagnation_cooldown"],
        )
        self.subgoal_reward = dict(self.config["reward"], waypoint_reach_bonus=self.hierarchy["subgoal_reach_bonus"])
        self.set_curriculum(self.curriculum_progress)

    def set_stage(self, stage_idx):
        if not isinstance(stage_idx, (int, np.integer)) or not 0 <= stage_idx < len(self.stages):
            raise ValueError("Invalid hierarchy stage index")
        self.stage_idx = int(stage_idx)

    def set_curriculum(self, progress):
        super().set_curriculum(progress)
        self.set_stage(min(int(progress * len(self.stages)), len(self.stages) - 1))

    def _sample_obstacles(self, layout, k, goal, low, high):
        rng = self.np_random
        start = self.start_tcp
        if layout == "normal":
            return rng.uniform(np.maximum(low, np.minimum(start, goal) - 0.22),
                               np.minimum(high, np.maximum(start, goal) + 0.22), (k, 3))
        direction, side, up, _ = _orthonormal_frame(start, goal)
        center = (start + goal) / 2
        # Use benchmark orientations with space between spheres for the training sampler.
        spacing = max(self.config["task"]["min_obstacle_separation"] + 1e-6,
                      self.config["curriculum"]["wall_spacing"])
        if layout == "wall":
            offsets = (np.arange(k) - (k - 1) / 2) * spacing
            # A small offset can clear both endpoints even on short approach tasks.
            return center + rng.uniform(-0.09, 0.09) * up + offsets[:, None] * side
        if layout == "u_shape":
            return center + spacing * np.array([np.zeros(3), side, -side,
                                                 1.85 * side - 0.55 * direction,
                                                 -1.85 * side - 0.55 * direction])
        slit = center + rng.choice([-1, 1]) * 0.09 * side
        return slit + spacing * np.array([1.05 * side, 2.05 * side, -1.05 * side,
                                          -2.05 * side, 1.3 * up])

    def _scene_spec(self, options, stage):
        rng = self.np_random
        fixed_obstacles = "obstacle_positions" in options
        k = options.get("num_obstacles")
        if k is None and fixed_obstacles:
            k = len(options["obstacle_positions"])
        if k is not None and (not isinstance(k, (int, np.integer)) or not 1 <= k <= 5):
            raise ValueError("Hierarchical scenes require 1..5 obstacles")
        layout = options.get("layout")
        if layout is None:
            blocked = options.get("blocked", rng.random() < stage["occluded_probability"])
            layouts = stage["occluded_layouts"]
            available = stage["max_obstacles"] if k is None else k
            if not fixed_obstacles and available < 5:
                layouts = [name for name in layouts if name == "wall"]
            layout = str(rng.choice(layouts or ["wall"])) if blocked else "normal"
        if layout not in LAYOUTS:
            raise ValueError(f"Unknown layout: {layout}")
        if k is None:
            if layout in ("u_shape", "narrow_passage"):
                k = 5
            else:
                minimum = min(3, stage["max_obstacles"]) if layout == "wall" else 1
                k = int(rng.integers(minimum, stage["max_obstacles"] + 1))
        if not fixed_obstacles and layout in ("u_shape", "narrow_passage") and k != 5:
            raise ValueError(f"Generated {layout} requires five obstacles")
        return layout, k

    def _reset_scene(self, options, stage, layout, k):
        task = self.config["task"]
        fixed_obstacles = "obstacle_positions" in options
        rng = self.np_random
        low, high = np.array(task["workspace_low"]), np.array(task["workspace_high"])
        moving = self.scenario == "dynamic_goal_dynamic_obstacles" and not options.get("freeze_objects")
        obs_margin = task["obstacle_radius"] + 2 * moving * task["obstacle_motion_amplitude"]
        goal_margin = 2 * moving * task["goal_motion_amplitude"]
        for _ in range(4000):
            if "goal_position" in options:
                goal = np.asarray(options["goal_position"], dtype=float)
                if goal.shape != (3,) or not np.isfinite(goal).all() or np.any(goal < low) or np.any(goal > high):
                    raise ValueError("Explicit goal must be finite and inside workspace")
            else:
                direction = rng.normal(size=3)
                goal = self.start_tcp + direction / np.linalg.norm(direction) * rng.uniform(*stage["target_radius"])
                if np.any(goal < low + goal_margin) or np.any(goal > high - goal_margin):
                    continue
            if fixed_obstacles:
                obstacles = np.asarray(options["obstacle_positions"], dtype=float)
                if obstacles.shape != (k, 3):
                    raise ValueError("Explicit obstacles must have shape (k,3)")
            else:
                obstacles = self._sample_obstacles(layout, k, goal, low + obs_margin, high - obs_margin)
                if np.any(obstacles < low + obs_margin) or np.any(obstacles > high - obs_margin):
                    continue
                a, b = np.triu_indices(k, 1)
                if np.any(np.linalg.norm(obstacles[a] - obstacles[b], axis=1) < task["min_obstacle_separation"]):
                    continue
                if layout == "normal" and is_line_blocked(self.start_tcp, goal, obstacles,
                                                          obs_radius=task["obstacle_radius"])[0]:
                    continue
            if not fixed_obstacles or "goal_position" not in options:
                if np.linalg.norm(obstacles - goal, axis=1).min() < task["min_goal_obstacle_distance"]:
                    continue
            # Let the base environment initialize physics, object phases, and all episode counters.
            base_options = dict(options, goal_position=goal, obstacle_positions=obstacles, num_obstacles=k,
                                blocked=False, allow_initial_collision=True)
            obs, info = super().reset(options=base_options)
            if options.get("allow_initial_collision") or info["min_distance"] >= task["min_initial_robot_clearance"]:
                return obs, info
            if fixed_obstacles:
                raise ValueError("Explicit obstacles start too close to the robot")
        raise RuntimeError(f"Could not sample {layout} for hierarchy stage {self.stage_idx}")

    def reset(self, *, seed=None, options=None):
        # Seed once for both the hierarchy sampler and the parent's motion phases.
        gym.Env.reset(self, seed=seed)
        options = dict(options or {})
        stage = self.stages[self.stage_idx]
        layout, k = self._scene_spec(options, stage)
        options.pop("layout", None)
        obs, info = self._reset_scene(options, stage, layout, k)
        self.layout = layout
        self.blocked = bool(options.get("blocked", layout != "normal"))
        self.curriculum_state.update(stage=self.stage_idx, max_obstacles=stage["max_obstacles"],
                                     target_radius=stage["target_radius"], blocked_probability=stage["occluded_probability"])
        self.min_link_clearance = info["min_distance"]
        self.ever_collision = self._native_collision()
        self.planning_time_ms = 0.0
        self.replan_count = self.subgoals_reached = 0
        self.progress_monitor.reset()
        self._plan()
        info.update(curriculum_stage=self.stage_idx, curriculum_max_obstacles=stage["max_obstacles"],
                    blocked=self.blocked, collision=self.ever_collision, no_collision=not self.ever_collision,
                    reward_terms={})
        return self._output(obs, info)

    def _plan(self):
        obstacles = self.obstacles[:self.num_obstacles]
        if self.planner_mode == "geometric":
            start = perf_counter()
            blocked, _ = is_line_blocked(self.tcp, self.goal, obstacles, obs_radius=self.planner.obs_radius)
            queue = [self.goal.copy()]
            self.plan_source = "direct"
            if blocked:
                candidates = generate_candidate_waypoints(
                    self.tcp, self.goal, obstacles, self.planner.workspace_low,
                    self.planner.workspace_high, obs_radius=self.planner.obs_radius,
                )
                queue = candidates[:1]
                self.plan_source = "geometric" if queue else "geometric_fallback"
            self.plan_feasible = bool(queue)
            self.planning_time_ms += (perf_counter() - start) * 1000
        else:
            plan = self.planner.plan(self.data.qpos[self.qadr].copy(), self.goal, obstacles,
                                     seed=int(self.np_random.integers(2**31)))
            self.plan_source = plan["source"]
            self.plan_feasible = plan["feasible"]
            self.planning_time_ms += plan["planning_time_ms"]
            queue = list(plan["subgoal_queue"]) if self.plan_feasible else []
            # The last RRT waypoint is the IK approximation of the final goal.
            if self.plan_source == "rrt_connect" and queue:
                queue.pop()
        if not queue or not np.array_equal(queue[-1], self.goal):
            queue.append(self.goal.copy())
        self.subgoal_queue = queue
        self._activate_head()

    @property
    def is_final_stage(self):
        return len(self.subgoal_queue) <= 1

    def _activate_head(self):
        self.active_subgoal = self.subgoal_queue[0].copy()
        self.prev_subgoal_distance = float(np.linalg.norm(self.active_subgoal - self.tcp))
        self.waypoint = self.active_subgoal
        self.waypoint_active = not self.is_final_stage
        self.data.mocap_pos[self.waypoint_mocap] = self.waypoint if self.waypoint_active else [5, 0, -5]

    def _output(self, obs, info):
        obs[12:15] = self.active_subgoal - self.tcp
        info.update(layout=self.layout, planner_mode=self.planner_mode, plan_source=self.plan_source,
                    plan_feasible=self.plan_feasible, replan_count=self.replan_count,
                    planning_time_ms=self.planning_time_ms, subgoals_reached=self.subgoals_reached,
                    active_subgoal=self.active_subgoal.tolist(), is_final_stage=self.is_final_stage,
                    waypoint_active=self.waypoint_active, min_link_clearance=self.min_link_clearance)
        return obs, info

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before stepping a new episode")
        previous_action = self.previous_action
        precision_paid = self.precision_paid
        # The base step owns IK, all ten contact checks and the true-goal episode metrics.
        obs, reward, terminated, truncated, info = super().step(action)
        self.min_link_clearance = min(self.min_link_clearance, info["min_distance"])
        self.subgoal_queue[-1] = self.goal.copy()
        if self.is_final_stage:
            self.active_subgoal = self.goal.copy()
        distance = float(np.linalg.norm(self.active_subgoal - self.tcp))
        if self.is_final_stage and distance <= self.config["task"]["success_tolerance"]:
            self.progress_monitor.reset()
            stagnant = False
        else:
            stagnant = self.planner_mode == "reachability_stagnation" and self.progress_monitor.update(distance)
        reached_subgoal = not self.is_final_stage and distance <= self.hierarchy["subgoal_tolerance"]
        if not self.is_final_stage:
            self.precision_paid = precision_paid
            info["precision_event"] = False
            reward, info["reward_terms"] = compute_reward(
                self.subgoal_reward, distance=distance, previous_distance=self.prev_subgoal_distance,
                obstacle_distances=info["obstacle_distances"], collision=info["collision"],
                action=self.previous_action, previous_action=previous_action, precision_event=False,
                truncated=False, waypoint_reach_event=reached_subgoal and not info["collision"],
            )
        self.prev_subgoal_distance = distance
        if reached_subgoal:
            self.subgoal_queue.pop(0)
            self.subgoals_reached += 1
            self._activate_head()
            self.progress_monitor.notify_switch()
        elif stagnant and self.replan_count < self.hierarchy["max_replans"]:
            self._plan()
            self.replan_count += 1
            self.progress_monitor.notify_switch()
        else:
            self.waypoint_active = not self.is_final_stage
        obs, info = self._output(obs, info)
        return obs, reward, terminated, truncated, info
