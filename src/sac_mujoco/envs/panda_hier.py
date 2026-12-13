"""Goal-conditioned SAC on the original Panda control and collision contract."""
from __future__ import annotations

from time import perf_counter

import gymnasium as gym
import numpy as np

from research.planner.joint_path import MuJoCoArmChecker, extract_tcp_subgoals, segment_free
from research.planner.reachability import ReachabilitySubgoalPlanner
from research.planner.stagnation import ProgressMonitor
from research.planner.waypoint import _orthonormal_frame, generate_candidate_waypoints, is_line_blocked
from sac_mujoco.config import ROOT
from sac_mujoco.envs.panda_paper_like import PandaPaperLikeEnv
from sac_mujoco.rewards import compute_reward

HIER_CONFIG = ROOT / "configs/panda_hier.yaml"
PLANNER_MODES = ("geometric", "reachability", "reachability_stagnation", "none")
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
        self.obs_goal_mode = self.hierarchy.get("obs_goal_mode", "final_goal")
        if self.obs_goal_mode not in ("final_goal", "active_subgoal"):
            raise ValueError(f"Unknown observation goal mode: {self.obs_goal_mode}")
        self.control_mode = self.hierarchy.get("control_mode", "cartesian_3d")
        if self.control_mode not in ("cartesian_3d", "joint_residual_7d"):
            raise ValueError(f"Unknown control mode: {self.control_mode}")
        default_obs_mode = "joint_residual_68d" if self.control_mode == "joint_residual_7d" else "legacy_45d"
        self.obs_mode = self.hierarchy.get("obs_mode", default_obs_mode)
        if self.obs_mode not in ("legacy_45d", "full_arm_61d", "joint_residual_68d"):
            raise ValueError(f"Unknown observation mode: {self.obs_mode}")
        self.joint_step = float(self.hierarchy.get("joint_step", 0.04))
        self.residual_scale = float(self.hierarchy.get("residual_scale", 0.04))
        self.safety_shield = bool(self.hierarchy.get("safety_shield", False))
        if self.control_mode == "joint_residual_7d":
            self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
        obs_dim = {"legacy_45d": 45, "full_arm_61d": 61, "joint_residual_68d": 68}[self.obs_mode]
        if obs_dim != 45:
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.path_q = []
        self.path_index = 0
        self.path_goal = None
        self._pending_joint_target = None
        self._replan_cooldown = 0
        self.previous_joint_action = np.zeros(7, dtype=float)
        limits = self.model.jnt_range[self.arm_joints]
        self._q_mid = 0.5 * (limits[:, 0] + limits[:, 1])
        self._q_half = np.maximum(0.5 * (limits[:, 1] - limits[:, 0]), 1e-6)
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
        static_probability = self.config["curriculum"].get("stage3_static_train_probability", 0.0)
        if (static_probability > 0 and self.stage_idx == 3 and not self.evaluation
                and not options.keys() & {"goal_position", "obstacle_positions", "freeze_objects"}
                and self.np_random.random() < static_probability):
            options["freeze_objects"] = True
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
        self.path_q = []
        self.path_index = 0
        self.path_goal = None
        self._pending_joint_target = None
        self._replan_cooldown = 0
        self.previous_joint_action = np.zeros(7, dtype=float)
        self.progress_monitor.reset()
        self._plan()
        info.update(curriculum_stage=self.stage_idx, curriculum_max_obstacles=stage["max_obstacles"],
                    blocked=self.blocked, collision=self.ever_collision, no_collision=not self.ever_collision,
                    reward_terms={})
        return self._output(obs, info)

    def _plan(self, is_replan: bool = False):
        obstacles = self.obstacles[:self.num_obstacles]
        if self.planner_mode == "none":
            queue = [self.goal.copy()]
            self.plan_source = "none"
            self.plan_feasible = True
            self.planning_time_ms += 0.0
        elif self.planner_mode == "geometric":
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
            q_curr = self.data.qpos[self.qadr].copy()
            seed = int(self.np_random.integers(2**31))
            plan = self.planner.plan(q_curr, self.goal, obstacles, seed=seed)
            self.planning_time_ms += plan["planning_time_ms"]
            queue = []
            if (is_replan and self.hierarchy.get("retain_valid_queue_on_replan_failure", False)
                    and not plan["feasible"] and self.plan_feasible and len(self.subgoal_queue) > 1):
                start = perf_counter()
                prev_queue = [*self.subgoal_queue[:-1], self.goal.copy()]
                if self._queue_segments_free(prev_queue, obstacles, q_curr, seed=seed):
                    queue = prev_queue
                    self.planning_time_ms += (perf_counter() - start) * 1000
            if not queue:
                self.plan_source = plan["source"]
                self.plan_feasible = plan["feasible"]
                if self.plan_feasible and plan.get("path_q"):
                    self.path_q = list(plan["path_q"])
                    self.path_index = 0
                    self.path_goal = self.checker.fk_tcp(self.path_q[-1])
                else:
                    self.path_q = []
                    self.path_index = 0
                    self.path_goal = None
                if (self.plan_feasible and self.hierarchy.get("dense_xyz_waypoints", False)
                        and plan.get("path_q")):
                    spacing = float(self.hierarchy.get("dense_xyz_spacing", 0.08))
                    queue = list(extract_tcp_subgoals(plan["path_q"], self.planner.checker, min_spacing=spacing))
                    if queue:
                        queue.pop()
                else:
                    queue = list(plan["subgoal_queue"]) if self.plan_feasible else []
                    # The last RRT waypoint is the IK approximation of the final goal.
                    if self.plan_source == "rrt_connect" and queue:
                        queue.pop()
        if not queue or not np.array_equal(queue[-1], self.goal):
            queue.append(self.goal.copy())
        self.subgoal_queue = queue
        self._activate_head()

    def _queue_segments_free(self, queue, obstacles, q_curr, *, seed):
        checker = self.planner.checker
        safety_margin = self.planner.safety_margin
        checker.sync_obstacles(obstacles)

        def in_collision(q):
            return checker.in_collision(q, safety_margin=safety_margin)

        for index, target in enumerate(queue):
            q_next = checker.solve_ik(target, q_curr, safety_margin=safety_margin, seed=seed + index + 1)
            if q_next is None or not segment_free(q_curr, q_next, in_collision, max_step=0.04):
                return False
            q_curr = q_next
        return True

    @property
    def is_final_stage(self):
        return len(self.subgoal_queue) <= 1

    def _activate_head(self):
        self.active_subgoal = self.subgoal_queue[0].copy()
        self.prev_subgoal_distance = float(np.linalg.norm(self.active_subgoal - self.tcp))
        self.waypoint = self.active_subgoal
        self.waypoint_active = not self.is_final_stage
        self.data.mocap_pos[self.waypoint_mocap] = self.waypoint if self.waypoint_active else [5, 0, -5]

    def _objects_at(self, time):
        if self._pending_joint_target is not None:
            self.data.ctrl[self.arm_actuators] = self._pending_joint_target
            self._pending_joint_target = None
        super()._objects_at(time)

    def _nominal_joint_delta(self, q_curr):
        if not self.path_q:
            return np.zeros(7, dtype=float), False
        while (self.path_index < len(self.path_q) - 1
               and float(np.max(np.abs(self.path_q[self.path_index] - q_curr))) <= self.joint_step * 0.5):
            self.path_index += 1
        delta = self.path_q[self.path_index] - q_curr
        scale = max(1.0, float(np.max(np.abs(delta))) / self.joint_step)
        return delta / scale, True

    def _segment_is_safe(self, q_curr, q_next, obstacles):
        self.checker.sync_obstacles(obstacles)
        margin = self.planner.safety_margin
        return segment_free(q_curr, q_next, lambda q: self.checker.in_collision(q, safety_margin=margin),
                            max_step=self.joint_step)

    def _output(self, obs, info):
        subgoal_relative = self.active_subgoal - self.tcp
        obs[12:15] = subgoal_relative
        if self.obs_goal_mode == "active_subgoal" and not self.is_final_stage:
            obs[6:9] = subgoal_relative
            obs[9:12] = 0.0  # Intermediate waypoints are fixed until a switch or replan.
        if self.obs_mode in ("full_arm_61d", "joint_residual_68d"):
            q = self.data.qpos[self.qadr]
            q_norm = np.clip((q - self._q_mid) / self._q_half, -1.0, 1.0)
            qvel_norm = np.clip(self.data.qvel[self.dofadr] / 2.0, -1.0, 1.0)
            cur_clear = float(np.clip(info["min_distance"] if info["min_distance"] is not None else 0.5, -0.1, 0.5))
            final_flag = 1.0 if self.is_final_stage else 0.0
            extra = [obs, q_norm, qvel_norm, np.array([cur_clear, final_flag], dtype=np.float32)]
            if self.obs_mode == "joint_residual_68d":
                dq_nom, _ = self._nominal_joint_delta(q.copy())
                extra.append(np.clip(dq_nom / max(self.joint_step, 1e-6), -1.0, 1.0))
            obs = np.concatenate(extra).astype(np.float32)
        info.update(layout=self.layout, planner_mode=self.planner_mode, plan_source=self.plan_source,
                    plan_feasible=self.plan_feasible, replan_count=self.replan_count,
                    planning_time_ms=self.planning_time_ms, subgoals_reached=self.subgoals_reached,
                    active_subgoal=self.active_subgoal.tolist(), is_final_stage=self.is_final_stage,
                    waypoint_active=self.waypoint_active, min_link_clearance=self.min_link_clearance)
        return obs, info

    def _step_joint_residual(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("joint_residual_7d requires a finite 7D action vector")
        action = np.clip(action, -1.0, 1.0)
        prev_ever_reached = self.ever_reached
        prev_ever_collision = self.ever_collision
        obstacles = self.obstacles[:self.num_obstacles]
        q_curr = self.data.qpos[self.qadr].copy()
        if self._replan_cooldown > 0:
            self._replan_cooldown -= 1
        dq_nom, has_path = self._nominal_joint_delta(q_curr)
        path_valid = (
            has_path
            and self.path_goal is not None
            and float(np.linalg.norm(self.path_goal - self.goal)) <= 0.05
            and self._segment_is_safe(q_curr, q_curr + dq_nom, obstacles)
        )
        if not path_valid and self._replan_cooldown == 0 and self.replan_count < self.hierarchy["max_replans"]:
            self._plan(is_replan=True)
            self.replan_count += 1
            self._replan_cooldown = int(self.hierarchy.get("stagnation_cooldown", 15))
            self.progress_monitor.notify_switch()
            dq_nom, has_path = self._nominal_joint_delta(q_curr)
            path_valid = (
                has_path
                and self.path_goal is not None
                and float(np.linalg.norm(self.path_goal - self.goal)) <= 0.05
                and self._segment_is_safe(q_curr, q_curr + dq_nom, obstacles)
            )
        if not path_valid:
            dq_nom = np.zeros(7, dtype=float)
        limits = self.model.jnt_range[self.arm_joints]
        margin = self.config["control"]["joint_limit_margin"]
        target = np.clip(q_curr + dq_nom + self.residual_scale * action, limits[:, 0] + margin, limits[:, 1] - margin)
        if self.safety_shield and not self._segment_is_safe(q_curr, target, obstacles):
            target = q_curr
        self._pending_joint_target = target
        obs, reward, terminated, truncated, info = super().step(np.zeros(3, dtype=float))
        reward_cfg = self.config["reward"]
        smooth_raw = -reward_cfg["action_smoothness"] * (3.0 / 7.0) * float(np.sum((action - self.previous_joint_action) ** 2))
        prev_smooth = info["reward_terms"].get("action_smoothness", 0.0)
        info["reward_terms"]["action_smoothness"] = smooth_raw
        reward += reward_cfg["scale"] * (smooth_raw - prev_smooth)
        self.previous_joint_action = action.copy()
        first_clean_goal_event = (not prev_ever_reached and self.ever_reached
                                  and not prev_ever_collision and not self.ever_collision)
        true_goal_dist = float(np.linalg.norm(self.goal - self.tcp))
        clean_reach_step_event = (not self.ever_collision) and (true_goal_dist <= self.config["task"]["success_tolerance"])
        clean_bonus = float(reward_cfg.get("clean_goal_first_bonus", 0.0))
        clean_step_bonus = float(reward_cfg.get("clean_reach_step_bonus", 0.0))
        extra = 0.0
        if clean_bonus > 0.0:
            b = clean_bonus if first_clean_goal_event else 0.0
            info["first_clean_goal_event"] = first_clean_goal_event
            info["reward_terms"]["clean_goal_first_bonus"] = b
            extra += b
        if clean_step_bonus > 0.0:
            sb = clean_step_bonus if clean_reach_step_event else 0.0
            info["clean_reach_step_event"] = clean_reach_step_event
            info["reward_terms"]["clean_reach_step_bonus"] = sb
            extra += sb
        if extra > 0.0:
            reward += reward_cfg["scale"] * extra
        self.min_link_clearance = min(self.min_link_clearance, info["min_distance"])
        self.subgoal_queue[-1] = self.goal.copy()
        if self.is_final_stage:
            self.active_subgoal = self.goal.copy()
        self.waypoint_active = not self.is_final_stage
        obs, info = self._output(obs, info)
        return obs, float(reward), terminated, truncated, info

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before stepping a new episode")
        if self.control_mode == "joint_residual_7d":
            return self._step_joint_residual(action)
        previous_action = self.previous_action
        precision_paid = self.precision_paid
        prev_ever_reached = self.ever_reached
        prev_ever_collision = self.ever_collision
        # The base step owns IK, all ten contact checks and the true-goal episode metrics.
        obs, reward, terminated, truncated, info = super().step(action)
        first_clean_goal_event = (not prev_ever_reached and self.ever_reached
                                  and not prev_ever_collision and not self.ever_collision)
        true_goal_dist = float(np.linalg.norm(self.goal - self.tcp))
        clean_reach_step_event = (not self.ever_collision) and (true_goal_dist <= self.config["task"]["success_tolerance"])
        reward_cfg = self.config["reward"]
        clean_bonus = float(reward_cfg.get("clean_goal_first_bonus", 0.0))
        clean_step_bonus = float(reward_cfg.get("clean_reach_step_bonus", 0.0))
        if clean_bonus > 0.0:
            info["first_clean_goal_event"] = first_clean_goal_event
        if clean_step_bonus > 0.0:
            info["clean_reach_step_event"] = clean_reach_step_event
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
        reached_subgoal = False
        if not self.is_final_stage:
            narrow_tol = self.hierarchy.get("narrow_intermediate_tolerance")
            tolerance = (float(narrow_tol) if self.layout == "narrow_passage" and narrow_tol is not None
                         else self.hierarchy["subgoal_tolerance"])
            reached_subgoal = distance <= tolerance
            self.precision_paid = precision_paid
            info["precision_event"] = False
            reward, info["reward_terms"] = compute_reward(
                self.subgoal_reward, distance=distance, previous_distance=self.prev_subgoal_distance,
                obstacle_distances=info["obstacle_distances"], collision=info["collision"],
                action=self.previous_action, previous_action=previous_action, precision_event=False,
                truncated=False, waypoint_reach_event=reached_subgoal and not info["collision"],
                first_clean_goal_event=first_clean_goal_event,
                clean_reach_step_event=clean_reach_step_event,
            )
        elif clean_bonus > 0.0 or clean_step_bonus > 0.0:
            extra = 0.0
            if clean_bonus > 0.0:
                b = clean_bonus if first_clean_goal_event else 0.0
                info["reward_terms"]["clean_goal_first_bonus"] = b
                extra += b
            if clean_step_bonus > 0.0:
                sb = clean_step_bonus if clean_reach_step_event else 0.0
                info["reward_terms"]["clean_reach_step_bonus"] = sb
                extra += sb
            if extra > 0.0:
                step_clip_min = reward_cfg.get("step_clip_min")
                if step_clip_min is None:
                    reward += reward_cfg["scale"] * extra
                else:
                    raw_total = reward_cfg["scale"] * sum(info["reward_terms"].values())
                    reward = float(max(raw_total, step_clip_min))
        self.prev_subgoal_distance = distance
        if reached_subgoal:
            self.subgoal_queue.pop(0)
            self.subgoals_reached += 1
            self._activate_head()
            self.progress_monitor.notify_switch()
        elif stagnant and self.replan_count < self.hierarchy["max_replans"]:
            self._plan(is_replan=True)
            self.replan_count += 1
            self.progress_monitor.notify_switch()
        else:
            self.waypoint_active = not self.is_final_stage
        obs, info = self._output(obs, info)
        return obs, reward, terminated, truncated, info
