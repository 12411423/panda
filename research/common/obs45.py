"""45D observation unpacking and subgoal injection utilities."""
from __future__ import annotations

import numpy as np


def unpack_obs45(obs) -> dict:
    """Decode the 45D PandaPaperLikeEnv observation into world-frame quantities."""
    s = np.asarray(obs, dtype=float).reshape(-1)
    if s.size != 45 or not np.isfinite(s).all():
        raise ValueError(f"Expected finite 45D observation, got shape {s.shape}")
    ee = s[0:3].copy()
    ee_vel = s[3:6].copy()
    goal_rel = s[6:9].copy()
    goal = ee + goal_rel
    goal_vel = s[9:12].copy()
    waypoint_rel = s[12:15].copy()
    waypoint_active = bool(np.linalg.norm(waypoint_rel) > 1e-9)
    waypoint = ee + waypoint_rel if waypoint_active else np.zeros(3, dtype=float)
    slots = s[15:45].reshape(5, 6)
    obstacles = []
    for slot in slots:
        if np.linalg.norm(slot) <= 1e-9:
            continue
        obstacles.append((ee + slot[0:3].copy(), slot[3:6].copy()))
    return {
        "ee": ee,
        "ee_vel": ee_vel,
        "goal_rel": goal_rel,
        "goal": goal,
        "goal_vel": goal_vel,
        "waypoint_rel": waypoint_rel,
        "waypoint": waypoint,
        "waypoint_active": waypoint_active,
        "obstacles": obstacles,
    }


def with_subgoal_obs45(obs, subgoal_world) -> np.ndarray:
    """Return a copy of a 45D observation with obs[12:15] set to subgoal_world - tcp."""
    out = np.asarray(obs, dtype=np.float32).copy().reshape(-1)
    if out.size != 45:
        raise ValueError(f"Expected 45D observation, got size {out.size}")
    if subgoal_world is None:
        out[12:15] = 0.0
    else:
        sub = np.asarray(subgoal_world, dtype=np.float32).reshape(3)
        out[12:15] = sub - out[0:3]
    return out
