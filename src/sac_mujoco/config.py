from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs/panda_v13.yaml"


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_config(path=DEFAULT_CONFIG):
    config = yaml.safe_load(Path(path).read_text())
    if config["implementation"] != "guide_reconstruction_v1":
        raise ValueError("Unknown task contract")
    if config["physics"]["timestep"] <= 0 or config["physics"]["n_substeps"] < 1:
        raise ValueError("Invalid physics/control timing")
    if "preserve_wrist_gains" in config["physics"] and not isinstance(config["physics"]["preserve_wrist_gains"], bool):
        raise ValueError("physics.preserve_wrist_gains must be a boolean")
    if config["control"]["ik_damping"] <= 0 or config["control"]["action_scale"] <= 0:
        raise ValueError("Invalid IK/action scale")
    reset_qpos = config["control"].get("reset_qpos")
    if reset_qpos is not None:
        if not isinstance(reset_qpos, (list, tuple)) or len(reset_qpos) not in (7, 9) or not all(_is_finite_number(x) for x in reset_qpos):
            raise ValueError("control.reset_qpos must be a list of 7 or 9 finite numbers")
    task = config["task"]
    if task["max_obstacles"] != 5 or task["max_episode_steps"] <= 0:
        raise ValueError("This observation contract has exactly five obstacle slots")
    if any(a >= b for a, b in zip(task["workspace_low"], task["workspace_high"])):
        raise ValueError("Workspace bounds are inverted")
    sampling_mode = task.get("obstacle_sampling_mode", "corridor")
    if sampling_mode not in {"corridor", "workspace_scatter"}:
        raise ValueError("task.obstacle_sampling_mode must be 'corridor' or 'workspace_scatter'")
    for key in ("min_goal_obstacle_distance", "min_initial_robot_clearance", "min_obstacle_separation"):
        if key in task and (not _is_finite_number(task[key]) or task[key] < 0):
            raise ValueError(f"task.{key} must be a nonnegative finite number")
    reward = config["reward"]
    if reward.get("precision_bonus_mode", "once") not in {"once", "per_step"}:
        raise ValueError("reward.precision_bonus_mode must be 'once' or 'per_step'")
    if "waypoint_reach_bonus" in reward and not _is_finite_number(reward["waypoint_reach_bonus"]):
        raise ValueError("reward.waypoint_reach_bonus must be a finite number")
    if "waypoint_goal_discount" in reward:
        disc = reward["waypoint_goal_discount"]
        if not _is_finite_number(disc) or not 0 <= disc <= 1:
            raise ValueError("reward.waypoint_goal_discount must be in [0, 1]")
    clean_bonus = reward.get("clean_goal_first_bonus", 0.0)
    if not _is_finite_number(clean_bonus) or clean_bonus < 0:
        raise ValueError("reward.clean_goal_first_bonus must be a nonnegative finite number")
    clean_step_bonus = reward.get("clean_reach_step_bonus", 0.0)
    if not _is_finite_number(clean_step_bonus) or clean_step_bonus < 0:
        raise ValueError("reward.clean_reach_step_bonus must be a nonnegative finite number")
    training = config.get("training")
    if isinstance(training, dict):
        if "learning_rate_final" in training:
            raise ValueError("Use training.learning_rate_end instead of training.learning_rate_final")
        lr_end = training.get("learning_rate_end")
        if lr_end is not None and (not _is_finite_number(lr_end) or lr_end <= 0):
            raise ValueError("training.learning_rate_end must be a positive finite number")
    curriculum = config["curriculum"]
    static_probability = curriculum.get("stage3_static_train_probability", 0.0)
    if not _is_finite_number(static_probability) or not 0 <= static_probability <= 1:
        raise ValueError("curriculum.stage3_static_train_probability must be in [0, 1]")
    hierarchy = config.get("hierarchy")
    if isinstance(hierarchy, dict):
        narrow_tolerance = hierarchy.get("narrow_intermediate_tolerance")
        if narrow_tolerance is not None and (not _is_finite_number(narrow_tolerance) or narrow_tolerance <= 0):
            raise ValueError("hierarchy.narrow_intermediate_tolerance must be a positive finite number")
        dense_spacing = hierarchy.get("dense_xyz_spacing")
        if dense_spacing is not None and (not _is_finite_number(dense_spacing) or dense_spacing <= 0):
            raise ValueError("hierarchy.dense_xyz_spacing must be a positive finite number")
    stages = curriculum.get("stages")
    if stages is not None:
        starts = [stage["start"] for stage in stages]
        if not starts or starts[0] != 0 or starts != sorted(set(starts)) or starts[-1] >= 1:
            raise ValueError("Curriculum stage starts must begin at zero and increase strictly below one")
        for stage in stages:
            low, high = stage["target_radius"]
            if not 0 < low <= high or not 1 <= stage["max_obstacles"] <= 5 or not 0 <= stage["blocked_probability"] <= 1:
                raise ValueError("Invalid curriculum stage geometry or probability")
    json.dumps(config, allow_nan=False)
    return deepcopy(config)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

