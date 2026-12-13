"""Guide Table 6, with each raw term exposed and the final scale applied once."""
import math
import numpy as np


def compute_reward(cfg, *, distance, previous_distance, obstacle_distances,
                   collision, action, previous_action, precision_event,
                   truncated, waypoint_progress=0.0,
                   waypoint_reach_event=False, goal_distance_multiplier=1.0,
                   first_clean_goal_event: bool = False,
                   clean_reach_step_event: bool = False):
    distances = np.asarray(obstacle_distances, dtype=float)
    action, previous_action = np.asarray(action, dtype=float), np.asarray(previous_action, dtype=float)
    if not (math.isfinite(distance) and math.isfinite(previous_distance)
            and math.isfinite(goal_distance_multiplier) and goal_distance_multiplier >= 0
            and np.isfinite(distances).all() and np.isfinite(action).all()
            and np.isfinite(previous_action).all()) or distance < 0:
        raise ValueError("Reward inputs must be finite; goal distance and multiplier must be nonnegative")
    if action.shape != (3,) or previous_action.shape != (3,):
        raise ValueError("Reward smoothness requires the shared 3D action contract")
    distance_floor = cfg.get("obstacle_distance_floor")
    proximity_distances = distances
    if distance_floor is not None:
        if not math.isfinite(distance_floor) or distance_floor <= -1.0:
            raise ValueError("obstacle_distance_floor must be finite and greater than -1")
        proximity_distances = np.maximum(distances, distance_floor)
    if np.any(proximity_distances <= -1.0):
        raise ValueError("Signed obstacle distance outside the documented reciprocal domain")
    minimum = float(distances.min()) if distances.size else None
    terms = dict(
        goal_distance=-cfg["goal_distance"]*0.5*float(goal_distance_multiplier)*distance**2,
        obstacle_proximity=-cfg["obstacle_proximity"]*float(np.sum((1/(1+proximity_distances))**cfg["obstacle_exponent"])),
        progress=cfg["progress"]*(previous_distance-distance),
        near_bonus=cfg["near_bonus"]*max(0.0,cfg["near_radius"]-distance),
        precision_bonus=cfg["precision_bonus"] if precision_event else 0.0,
        safety=-cfg["safety_penalty"]*max(0.0,cfg["safety_distance"]-minimum) if minimum is not None else 0.0,
        collision=-cfg["collision_penalty"] if collision else 0.0,
        action_smoothness=-cfg["action_smoothness"]*float(np.sum((action-previous_action)**2)),
        giveup=-cfg["giveup_penalty"]*distance if truncated and distance>cfg["precision_tolerance"] else 0.0,
        waypoint_progress=cfg["waypoint_progress"]*waypoint_progress,
        waypoint_reach_bonus=float(cfg.get("waypoint_reach_bonus",0.0)) if waypoint_reach_event else 0.0,
    )
    clean_bonus = cfg.get("clean_goal_first_bonus", 0.0)
    if clean_bonus > 0:
        terms["clean_goal_first_bonus"] = float(clean_bonus) if first_clean_goal_event else 0.0
    clean_step_bonus = cfg.get("clean_reach_step_bonus", 0.0)
    if clean_step_bonus > 0:
        terms["clean_reach_step_bonus"] = float(clean_step_bonus) if clean_reach_step_event else 0.0
    total = cfg["scale"]*sum(terms.values())
    if not math.isfinite(total):
        raise ValueError("Reward is not finite")
    step_clip_min = cfg.get("step_clip_min")
    if step_clip_min is not None:
        if not math.isfinite(step_clip_min):
            raise ValueError("step_clip_min must be finite")
        total = max(total, step_clip_min)
    return float(total), {key:float(value) for key,value in terms.items()}

