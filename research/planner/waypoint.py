"""Line-of-sight occlusion detection and 3D candidate detour waypoint generation."""
from __future__ import annotations

import numpy as np


def point_to_segment_distance(point, a, b) -> float:
    """Euclidean distance from point to closed line segment [a, b]."""
    p = np.asarray(point, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def is_line_blocked(start, goal, obstacles, obs_radius: float = 0.04, clearance: float = 0.07):
    """Check whether any obstacle sphere intrudes within obs_radius + clearance of [start, goal]."""
    obs_arr = np.asarray(obstacles, dtype=float)
    if obs_arr.size == 0:
        return False, []
    obs_arr = obs_arr.reshape(-1, 3)
    thresh = float(obs_radius + clearance)
    blocking = [
        idx for idx, center in enumerate(obs_arr)
        if point_to_segment_distance(center, start, goal) < thresh
    ]
    return bool(blocking), blocking


def _orthonormal_frame(ee: np.ndarray, goal: np.ndarray):
    delta = goal - ee
    length = float(np.linalg.norm(delta))
    if length < 1e-8:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.0
    direction = delta / length
    side = np.cross(direction, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(side) < 1e-7:
        side = np.cross(direction, np.array([0.0, 1.0, 0.0]))
    side /= np.linalg.norm(side)
    up = np.cross(side, direction)
    if up[2] < 0:
        up = -up
    up /= np.linalg.norm(up)
    return direction, side, up, length


def generate_candidate_waypoints(
    ee,
    goal,
    obstacles,
    workspace_low,
    workspace_high,
    *,
    obs_radius: float = 0.04,
    clearance: float = 0.07,
) -> list[np.ndarray]:
    """Generate workspace-bounded, obstacle-clear detour waypoint candidates."""
    ee = np.asarray(ee, dtype=float).reshape(3)
    goal = np.asarray(goal, dtype=float).reshape(3)
    low = np.asarray(workspace_low, dtype=float).reshape(3) + 0.02
    high = np.asarray(workspace_high, dtype=float).reshape(3) - 0.02
    obs_arr = np.asarray(obstacles, dtype=float).reshape(-1, 3) if len(obstacles) else np.zeros((0, 3))

    blocked, blocking_indices = is_line_blocked(ee, goal, obs_arr, obs_radius=obs_radius, clearance=clearance)
    if not blocked:
        return [goal.copy()]

    direction, side, up, length = _orthonormal_frame(ee, goal)
    blockers = obs_arr[blocking_indices]
    t_vals = np.clip((blockers - ee) @ direction, 0.1 * length, 0.9 * length)
    t_mid = float(np.mean(t_vals))
    anchor = ee + t_mid * direction

    lateral_spread = float(np.max(np.abs((blockers - anchor) @ side))) if len(blockers) else 0.0
    vertical_spread = float(np.max((blockers - anchor) @ up)) if len(blockers) else 0.0
    min_clear = float(obs_radius + clearance)
    base_lat = lateral_spread + min_clear + 0.06
    base_up = max(0.0, vertical_spread) + min_clear + 0.07

    dirs = [
        (side, base_lat),
        (-side, base_lat),
        (up, base_up),
        ((side + up) / np.sqrt(2.0), max(base_lat, base_up)),
        ((-side + up) / np.sqrt(2.0), max(base_lat, base_up)),
    ]
    raw_candidates = []
    for scale in (1.0, 1.45):
        for vec, dist in dirs:
            cand = np.clip(anchor + scale * dist * vec, low, high)
            raw_candidates.append(cand)

    valid = []
    for cand in raw_candidates:
        if len(obs_arr) and float(np.min(np.linalg.norm(obs_arr - cand, axis=1))) < min_clear:
            continue
        if any(float(np.linalg.norm(cand - prev)) < 0.02 for prev in valid):
            continue
        valid.append(cand)
    return valid


def fixed_side_waypoint(
    ee,
    goal,
    obstacles,
    workspace_low,
    workspace_high,
    *,
    waypoint_clearance: float = 0.12,
    side_sign: float = 1.0,
) -> np.ndarray:
    """Deterministic lateral waypoint matching Guide 1 wall construction for B1 evaluation."""
    ee = np.asarray(ee, dtype=float).reshape(3)
    goal = np.asarray(goal, dtype=float).reshape(3)
    low = np.asarray(workspace_low, dtype=float).reshape(3)
    high = np.asarray(workspace_high, dtype=float).reshape(3)
    obs_arr = np.asarray(obstacles, dtype=float).reshape(-1, 3) if len(obstacles) else np.zeros((0, 3))
    _, side, _, _ = _orthonormal_frame(ee, goal)
    center = 0.5 * (ee + goal)
    max_lat = float(np.max(np.abs((obs_arr - center) @ side))) if len(obs_arr) else 0.0
    wp = center + side_sign * side * (max_lat + waypoint_clearance)
    return np.clip(wp, low, high)
