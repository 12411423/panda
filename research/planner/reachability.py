"""C-space reachability-filtered subgoal planner (Guide 2 Stage 1)."""
from __future__ import annotations

import time

import numpy as np

from research.planner.joint_path import (
    MuJoCoArmChecker,
    extract_tcp_subgoals,
    rrt_connect,
    segment_free,
)
from research.planner.waypoint import generate_candidate_waypoints, is_line_blocked


class ReachabilitySubgoalPlanner:
    """High-level planner selecting full-arm collision-free subgoals via IK + RRT-Connect."""

    def __init__(
        self,
        checker: MuJoCoArmChecker,
        workspace_low,
        workspace_high,
        *,
        obs_radius: float = 0.04,
        clearance: float = 0.07,
        safety_margin: float = 0.005,
        seg_step: float = 0.04,
        rrt_iters: int = 500,
    ):
        self.checker = checker
        self.workspace_low = np.asarray(workspace_low, dtype=float).reshape(3)
        self.workspace_high = np.asarray(workspace_high, dtype=float).reshape(3)
        self.obs_radius = float(obs_radius)
        self.clearance = float(clearance)
        self.safety_margin = float(safety_margin)
        self.seg_step = float(seg_step)
        self.rrt_iters = int(rrt_iters)

    def plan(self, q_now, goal_pos, obstacle_positions, *, seed: int = 0) -> dict:
        t0 = time.perf_counter()
        q_now = np.asarray(q_now, dtype=float).reshape(7)
        goal = np.asarray(goal_pos, dtype=float).reshape(3)
        obs_arr = np.asarray(obstacle_positions, dtype=float).reshape(-1, 3) if len(obstacle_positions) else np.zeros((0, 3))

        self.checker.sync_obstacles(obs_arr)
        ee = self.checker.fk_tcp(q_now)
        coll_fn = lambda q: self.checker.in_collision(q, safety_margin=self.safety_margin)

        if coll_fn(q_now):
            return {
                "feasible": False,
                "source": "start_in_collision",
                "subgoal_xyz": goal.copy(),
                "subgoal_queue": [],
                "path_q": [],
                "planning_time_ms": (time.perf_counter() - t0) * 1000.0,
                "min_link_clearance": self.checker.min_link_clearance(q_now),
            }

        q_goal = self.checker.solve_ik(goal, q_now, safety_margin=self.safety_margin, seed=seed)
        if q_goal is None:
            return {
                "feasible": False,
                "source": "goal_ik_infeasible",
                "subgoal_xyz": goal.copy(),
                "subgoal_queue": [],
                "path_q": [],
                "planning_time_ms": (time.perf_counter() - t0) * 1000.0,
                "min_link_clearance": float("nan"),
            }

        blocked, _ = is_line_blocked(ee, goal, obs_arr, obs_radius=self.obs_radius, clearance=self.clearance)
        if not blocked and segment_free(q_now, q_goal, coll_fn, max_step=self.seg_step):
            clr = min(self.checker.min_link_clearance(q_now), self.checker.min_link_clearance(q_goal))
            return {
                "feasible": True,
                "source": "direct",
                "subgoal_xyz": goal.copy(),
                "subgoal_queue": [goal.copy()],
                "path_q": [q_now.copy(), q_goal.copy()],
                "planning_time_ms": (time.perf_counter() - t0) * 1000.0,
                "min_link_clearance": float(clr),
            }

        candidates = generate_candidate_waypoints(
            ee, goal, obs_arr, self.workspace_low, self.workspace_high,
            obs_radius=self.obs_radius, clearance=self.clearance,
        )
        best_cand = None
        best_score = float("-inf")
        for idx, cand in enumerate(candidates):
            q_cand = self.checker.solve_ik(cand, q_now, safety_margin=self.safety_margin, n_restarts=5, seed=seed + idx + 1)
            if q_cand is None:
                continue
            if not segment_free(q_now, q_cand, coll_fn, max_step=self.seg_step):
                continue
            if not segment_free(q_cand, q_goal, coll_fn, max_step=self.seg_step):
                continue
            clr = min(self.checker.min_link_clearance(q_cand), self.checker.min_link_clearance(q_goal))
            path_len = float(np.linalg.norm(q_cand - q_now) + np.linalg.norm(q_goal - q_cand))
            score = min(clr, 0.25) - 0.12 * path_len
            if score > best_score:
                best_score = score
                best_cand = (cand.copy(), q_cand.copy(), clr)

        if best_cand is not None:
            cand_xyz, q_cand, clr = best_cand
            return {
                "feasible": True,
                "source": "candidate_ik",
                "subgoal_xyz": cand_xyz,
                "subgoal_queue": [cand_xyz, goal.copy()],
                "path_q": [q_now.copy(), q_cand, q_goal.copy()],
                "planning_time_ms": (time.perf_counter() - t0) * 1000.0,
                "min_link_clearance": float(clr),
            }

        rrt = rrt_connect(
            q_now, q_goal, self.checker,
            max_iters=self.rrt_iters, seg_step=self.seg_step,
            safety_margin=self.safety_margin, seed=seed,
        )
        if rrt["success"]:
            queue = extract_tcp_subgoals(rrt["path_q"], self.checker, min_spacing=0.08)
            return {
                "feasible": True,
                "source": "rrt_connect",
                "subgoal_xyz": queue[0].copy() if queue else goal.copy(),
                "subgoal_queue": queue,
                "path_q": rrt["path_q"],
                "planning_time_ms": (time.perf_counter() - t0) * 1000.0,
                "min_link_clearance": float(rrt["min_link_clearance"]),
            }

        return {
            "feasible": False,
            "source": "rrt_failed",
            "subgoal_xyz": goal.copy(),
            "subgoal_queue": [],
            "path_q": [],
            "planning_time_ms": (time.perf_counter() - t0) * 1000.0,
            "min_link_clearance": float("nan"),
        }
