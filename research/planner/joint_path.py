"""Full-arm MuJoCo C-space collision checking, 7-DoF IK, and RRT-Connect planning."""
from __future__ import annotations

from pathlib import Path
import time

import mujoco
import numpy as np

from sac_mujoco.config import DEFAULT_CONFIG, load_config
from sac_mujoco.scene import scene_xml


def segment_free(q0, q1, collision_fn, max_step: float = 0.035) -> bool:
    """Check whether linear joint-space segment [q0, q1] is collision-free."""
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    max_diff = float(np.max(np.abs(q1 - q0)))
    n = max(1, int(np.ceil(max_diff / max_step)))
    for u in np.linspace(0.0, 1.0, n + 1):
        q = (1.0 - u) * q0 + u * q1
        if collision_fn(q):
            return False
    return True


class MuJoCoArmChecker:
    """Independent-MjData full-arm collision, clearance, and 7-DoF IK checker."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.arm_joints = np.array([self._id(mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)])
        self.qadr = self.model.jnt_qposadr[self.arm_joints]
        self.dofadr = self.model.jnt_dofadr[self.arm_joints]
        self.limits = self.model.jnt_range[self.arm_joints].copy()
        self.tcp_site = self._id(mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.obstacle_geoms = [self._id(mujoco.mjtObj.mjOBJ_GEOM, f"obstacle{i}_geom") for i in range(5)]
        self.obstacle_mocaps = [
            int(self.model.body_mocapid[self._id(mujoco.mjtObj.mjOBJ_BODY, f"obstacle{i}")])
            for i in range(5)
        ]
        self.static_env_geoms = {
            self._id(mujoco.mjtObj.mjOBJ_GEOM, "table"),
            self._id(mujoco.mjtObj.mjOBJ_GEOM, "floor"),
        }

        robot_bodies = set()
        root_body = self._id(mujoco.mjtObj.mjOBJ_BODY, "link0")
        for body in range(1, self.model.nbody):
            ancestor = body
            while ancestor and ancestor != root_body:
                ancestor = int(self.model.body_parentid[ancestor])
            if ancestor == root_body:
                robot_bodies.add(body)
        self.robot_geoms = [
            i for i in range(self.model.ngeom)
            if self.model.geom_bodyid[i] in robot_bodies
            and (self.model.geom_contype[i] or self.model.geom_conaffinity[i])
        ]
        self._robot_set = set(self.robot_geoms)
        self.num_obstacles = 0
        self._active_obstacle_set: set[int] = set()

        mujoco.mj_resetDataKeyframe(self.model, self.data, self._id(mujoco.mjtObj.mjOBJ_KEY, "home"))
        self.data.qpos[7:9] = [0.04, 0.04]
        self.sync_obstacles([])

    @classmethod
    def from_config(cls, config_path: Path | str = DEFAULT_CONFIG, *, config: dict | None = None):
        cfg = load_config(config_path) if config is None else config
        model = mujoco.MjModel.from_xml_string(scene_xml(cfg))
        return cls(model)

    def _id(self, kind, name: str) -> int:
        val = mujoco.mj_name2id(self.model, kind, name)
        if val < 0:
            raise ValueError(f"Missing model element {name}")
        return int(val)

    def sync_obstacles(self, obstacle_positions) -> None:
        obs_arr = np.asarray(obstacle_positions, dtype=float).reshape(-1, 3) if len(obstacle_positions) else np.zeros((0, 3))
        if len(obs_arr) > 5:
            raise ValueError(f"At most 5 obstacles supported, got {len(obs_arr)}")
        self.num_obstacles = len(obs_arr)
        self._active_obstacle_set = set(self.obstacle_geoms[: self.num_obstacles])
        for i, mocap in enumerate(self.obstacle_mocaps):
            self.data.mocap_pos[mocap] = obs_arr[i] if i < self.num_obstacles else [5.0 + i, 0.0, -5.0]

    def in_limits(self, q7, margin: float = 0.001) -> bool:
        q = np.asarray(q7, dtype=float).reshape(7)
        if not np.isfinite(q).all():
            return False
        return bool(np.all(q >= self.limits[:, 0] + margin) and np.all(q <= self.limits[:, 1] - margin))

    def _set_q7(self, q7) -> None:
        self.data.qpos[self.qadr] = np.asarray(q7, dtype=float).reshape(7)
        self.data.qpos[7:9] = [0.04, 0.04]
        mujoco.mj_forward(self.model, self.data)

    def fk_tcp(self, q7) -> np.ndarray:
        self._set_q7(q7)
        return self.data.site_xpos[self.tcp_site].copy()

    def _current_min_clearance(self, distmax: float = 10.0) -> float:
        if self.num_obstacles == 0:
            return float("inf")
        min_d = float("inf")
        for g_obs in self.obstacle_geoms[: self.num_obstacles]:
            for g_rob in self.robot_geoms:
                d = mujoco.mj_geomDistance(self.model, self.data, g_rob, g_obs, distmax, None)
                if d < min_d:
                    min_d = float(d)
        return min_d

    def min_link_clearance(self, q7) -> float:
        self._set_q7(q7)
        return self._current_min_clearance(10.0)

    def in_collision(self, q7, *, safety_margin: float = 0.0, limit_margin: float = 0.001) -> bool:
        if not self.in_limits(q7, margin=limit_margin):
            return True
        self._set_q7(q7)
        for contact in self.data.contact:
            if contact.dist > 0.0:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            a_rob, b_rob = a in self._robot_set, b in self._robot_set
            if a_rob and b_rob:
                return True
            if (a_rob and b in self._active_obstacle_set) or (b_rob and a in self._active_obstacle_set):
                return True
            if (a_rob and b in self.static_env_geoms) or (b_rob and a in self.static_env_geoms):
                return True
        if safety_margin > 0.0 and self.num_obstacles > 0:
            if self._current_min_clearance(distmax=safety_margin + 0.02) < safety_margin:
                return True
        return False

    def solve_ik(
        self,
        target_pos,
        q_init,
        *,
        max_iters: int = 80,
        tol: float = 0.015,
        damping: float = 0.06,
        safety_margin: float = 0.0,
        n_restarts: int = 8,
        seed: int = 0,
    ) -> np.ndarray | None:
        target = np.asarray(target_pos, dtype=float).reshape(3)
        q_seed0 = np.asarray(q_init, dtype=float).reshape(7)
        rng = np.random.default_rng(seed)
        low = self.limits[:, 0] + 0.002
        high = self.limits[:, 1] - 0.002
        jac = np.zeros((3, self.model.nv))

        starts = [np.clip(q_seed0, low, high)]
        for r in range(n_restarts):
            if r == 0:
                q_r = np.array([0.0, -0.78539816, 0.0, -2.35619449, 0.0, 1.57079633, 0.78539816])
            else:
                q_r = q_seed0 + rng.normal(0.0, 0.45, size=7)
            starts.append(np.clip(q_r, low, high))

        best_q = None
        best_score = float("-inf")
        for q0 in starts:
            q = q0.copy()
            for _ in range(max_iters):
                tcp = self.fk_tcp(q)
                err = target - tcp
                err_norm = float(np.linalg.norm(err))
                if err_norm <= tol:
                    break
                mujoco.mj_jacSite(self.model, self.data, jac, None, self.tcp_site)
                j = jac[:, self.dofadr]
                step_err = err if err_norm <= 0.10 else err * (0.10 / err_norm)
                dq = j.T @ np.linalg.solve(j @ j.T + (damping ** 2) * np.eye(3), step_err)
                dq_norm = float(np.linalg.norm(dq))
                if dq_norm > 0.25:
                    dq *= 0.25 / dq_norm
                q = np.clip(q + dq, low, high)

            tcp = self.fk_tcp(q)
            if float(np.linalg.norm(target - tcp)) > tol:
                continue
            if self.in_collision(q, safety_margin=safety_margin):
                continue
            clr = self._current_min_clearance(10.0) if self.num_obstacles > 0 else 1.0
            score = min(clr, 0.30) - 0.05 * float(np.linalg.norm(q - q_seed0))
            if score > best_score:
                best_score = score
                best_q = q.copy()
        return best_q


def _steer(q_from: np.ndarray, q_to: np.ndarray, step_size: float) -> np.ndarray:
    diff = q_to - q_from
    dist = float(np.linalg.norm(diff))
    if dist <= step_size:
        return q_to.copy()
    return q_from + diff * (step_size / dist)


def _trace_path(parents: list[int], nodes: list[np.ndarray], idx: int) -> list[np.ndarray]:
    out = []
    while idx != -1:
        out.append(nodes[idx].copy())
        idx = parents[idx]
    out.reverse()
    return out


def _shortcut_path(path: list[np.ndarray], collision_fn, seg_step: float, rng: np.random.Generator, passes: int = 30) -> list[np.ndarray]:
    pts = [p.copy() for p in path]
    for _ in range(passes):
        if len(pts) <= 2:
            break
        i, j = sorted(rng.integers(0, len(pts), size=2).tolist())
        if j <= i + 1:
            continue
        if segment_free(pts[i], pts[j], collision_fn, max_step=seg_step):
            pts = pts[: i + 1] + pts[j:]
    return pts


def rrt_connect(
    q_start,
    q_goal,
    checker: MuJoCoArmChecker,
    *,
    max_iters: int = 600,
    step_size: float = 0.22,
    seg_step: float = 0.04,
    safety_margin: float = 0.01,
    goal_bias: float = 0.15,
    seed: int = 0,
) -> dict:
    """Bidirectional RRT-Connect planner in 7D Panda joint space."""
    t0 = time.perf_counter()
    q_s = np.asarray(q_start, dtype=float).reshape(7)
    q_g = np.asarray(q_goal, dtype=float).reshape(7)
    coll_fn = lambda q: checker.in_collision(q, safety_margin=safety_margin)

    if coll_fn(q_s) or coll_fn(q_g):
        return {
            "success": False,
            "path_q": [],
            "planning_time_ms": (time.perf_counter() - t0) * 1000.0,
            "min_link_clearance": float("nan"),
            "iterations": 0,
        }

    if segment_free(q_s, q_g, coll_fn, max_step=seg_step):
        path = [q_s.copy(), q_g.copy()]
        clr = _path_min_clearance(path, checker)
        return {
            "success": True,
            "path_q": path,
            "planning_time_ms": (time.perf_counter() - t0) * 1000.0,
            "min_link_clearance": clr,
            "iterations": 0,
        }

    rng = np.random.default_rng(seed)
    low = checker.limits[:, 0] + 0.002
    high = checker.limits[:, 1] - 0.002

    nodes_a, parents_a = [q_s.copy()], [-1]
    nodes_b, parents_b = [q_g.copy()], [-1]
    swapped = False

    def extend(nodes, parents, target):
        dists = np.linalg.norm(np.asarray(nodes) - target, axis=1)
        near_idx = int(np.argmin(dists))
        q_near = nodes[near_idx]
        q_new = _steer(q_near, target, step_size)
        if not segment_free(q_near, q_new, coll_fn, max_step=seg_step):
            return "trapped", None
        nodes.append(q_new)
        parents.append(near_idx)
        new_idx = len(nodes) - 1
        if float(np.linalg.norm(q_new - target)) < 1e-6:
            return "reached", new_idx
        return "advanced", new_idx

    for it in range(1, max_iters + 1):
        if rng.random() < goal_bias:
            q_rand = nodes_b[0].copy()
        else:
            q_rand = rng.uniform(low, high)
        status, idx_a = extend(nodes_a, parents_a, q_rand)
        if status != "trapped":
            q_target = nodes_a[idx_a]
            while True:
                c_status, idx_b = extend(nodes_b, parents_b, q_target)
                if c_status == "reached":
                    path_a = _trace_path(parents_a, nodes_a, idx_a)
                    path_b = _trace_path(parents_b, nodes_b, idx_b)
                    if swapped:
                        raw_path = path_b + list(reversed(path_a[:-1]))
                    else:
                        raw_path = path_a + list(reversed(path_b[:-1]))
                    smooth_path = _shortcut_path(raw_path, coll_fn, seg_step, rng, passes=30)
                    clr = _path_min_clearance(smooth_path, checker)
                    return {
                        "success": True,
                        "path_q": smooth_path,
                        "planning_time_ms": (time.perf_counter() - t0) * 1000.0,
                        "min_link_clearance": clr,
                        "iterations": it,
                    }
                if c_status == "trapped":
                    break
        nodes_a, nodes_b = nodes_b, nodes_a
        parents_a, parents_b = parents_b, parents_a
        swapped = not swapped

    return {
        "success": False,
        "path_q": [],
        "planning_time_ms": (time.perf_counter() - t0) * 1000.0,
        "min_link_clearance": float("nan"),
        "iterations": max_iters,
    }


def _path_min_clearance(path_q: list[np.ndarray], checker: MuJoCoArmChecker, step: float = 0.05) -> float:
    if checker.num_obstacles == 0 or not path_q:
        return float("inf")
    min_c = float("inf")
    for idx in range(len(path_q) - 1):
        q0, q1 = path_q[idx], path_q[idx + 1]
        n = max(1, int(np.ceil(float(np.max(np.abs(q1 - q0))) / step)))
        for u in np.linspace(0.0, 1.0, n + 1):
            c = checker.min_link_clearance((1.0 - u) * q0 + u * q1)
            if c < min_c:
                min_c = c
    return min_c


def extract_tcp_subgoals(path_q: list[np.ndarray], checker: MuJoCoArmChecker, min_spacing: float = 0.08) -> list[np.ndarray]:
    """Convert a joint-space path into spaced 3D TCP subgoals ending at the final TCP."""
    if not path_q:
        return []
    tcp_pts = []
    for idx in range(len(path_q) - 1):
        q0, q1 = path_q[idx], path_q[idx + 1]
        n = max(1, int(np.ceil(float(np.max(np.abs(q1 - q0))) / 0.08)))
        for u in np.linspace(0.0, 1.0, n, endpoint=False):
            tcp_pts.append(checker.fk_tcp((1.0 - u) * q0 + u * q1))
    tcp_pts.append(checker.fk_tcp(path_q[-1]))

    subgoals = []
    last = tcp_pts[0]
    for pt in tcp_pts[1:-1]:
        if float(np.linalg.norm(pt - last)) >= min_spacing:
            subgoals.append(pt.copy())
            last = pt
    if len(tcp_pts) >= 2:
        subgoals.append(tcp_pts[-1].copy())
    return subgoals
