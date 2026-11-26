import numpy as np
import pytest

from research.common.obs45 import unpack_obs45, with_subgoal_obs45
from research.planner.joint_path import MuJoCoArmChecker, rrt_connect, segment_free
from research.planner.reachability import ReachabilitySubgoalPlanner
from research.planner.stagnation import ProgressMonitor
from research.planner.waypoint import generate_candidate_waypoints, is_line_blocked
from sac_mujoco.config import ROOT, load_config
from sac_mujoco.envs.panda_paper_like import PandaPaperLikeEnv

ALIGNED = ROOT / "configs/panda_v14_aligned.yaml"


def test_obs45_unpack_and_subgoal_injection_match_env():
    env = PandaPaperLikeEnv(ALIGNED, evaluation=True)
    try:
        obs, _ = env.reset(seed=5, options={"num_obstacles": 3, "blocked": True})
        decoded = unpack_obs45(obs)
        np.testing.assert_allclose(decoded["ee"], env.tcp, atol=1e-6)
        np.testing.assert_allclose(decoded["goal"], env.goal, atol=1e-6)
        assert decoded["waypoint_active"] is True
        np.testing.assert_allclose(decoded["waypoint"], env.waypoint, atol=1e-6)
        assert len(decoded["obstacles"]) == 3
        for idx, (center, vel) in enumerate(decoded["obstacles"]):
            np.testing.assert_allclose(center, env.obstacles[idx], atol=1e-6)
            np.testing.assert_allclose(vel, env.obstacle_velocity[idx], atol=1e-6)

        new_sub = np.array([0.42, 0.25, 0.55])
        injected = with_subgoal_obs45(obs, new_sub)
        assert injected.shape == (45,) and injected.dtype == np.float32
        np.testing.assert_allclose(injected[12:15], new_sub - injected[0:3], atol=1e-6)
        cleared = with_subgoal_obs45(injected, None)
        np.testing.assert_array_equal(cleared[12:15], np.zeros(3, dtype=np.float32))
    finally:
        env.close()


def test_waypoint_line_block_and_candidates():
    low = np.array([0.15, -0.45, 0.15])
    high = np.array([0.75, 0.45, 0.80])
    ee = np.array([0.30, 0.0, 0.50])
    goal = np.array([0.65, 0.0, 0.50])

    blocked, idxs = is_line_blocked(ee, goal, np.array([[0.48, 0.30, 0.50]]))
    assert not blocked and idxs == []
    clear_cands = generate_candidate_waypoints(ee, goal, [], low, high)
    assert len(clear_cands) == 1 and np.allclose(clear_cands[0], goal)

    wall = np.array([[0.48, -0.09, 0.50], [0.48, 0.0, 0.50], [0.48, 0.09, 0.50]])
    blocked, idxs = is_line_blocked(ee, goal, wall)
    assert blocked and len(idxs) == 3
    cands = generate_candidate_waypoints(ee, goal, wall, low, high)
    assert len(cands) >= 2
    for c in cands:
        assert np.all(c >= low) and np.all(c <= high)
        assert np.min(np.linalg.norm(wall - c, axis=1)) >= 0.11 - 1e-9


def test_mujoco_arm_checker_isolated_deterministic_and_segment_free():
    cfg = load_config(ALIGNED)
    env = PandaPaperLikeEnv(ALIGNED, config=cfg)
    checker = MuJoCoArmChecker.from_config(ALIGNED, config=cfg)
    try:
        env.reset(seed=0, options={"num_obstacles": 0})
        q_ready = np.array(cfg["control"]["reset_qpos"][:7], dtype=float)
        before_qpos = env.data.qpos.copy()

        assert not checker.in_collision(q_ready)
        tcp_ready = checker.fk_tcp(q_ready)
        np.testing.assert_allclose(tcp_ready, [0.307, 0.0, 0.487], atol=1e-3)

        # Deliberate collision at TCP position.
        checker.sync_obstacles([tcp_ready])
        assert checker.in_collision(q_ready) is True
        assert checker.in_collision(q_ready) is True  # deterministic repeat
        np.testing.assert_array_equal(env.data.qpos, before_qpos)

        # segment_free catches thin barrier along joint interpolation.
        q_a = np.zeros(7)
        q_b = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        assert not segment_free(q_a, q_b, lambda q: 0.48 <= q[0] <= 0.52, max_step=0.02)
        assert segment_free(q_a, np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), lambda q: 0.48 <= q[0] <= 0.52, max_step=0.02)
    finally:
        env.close()


def test_reachability_planner_and_servo_execution_on_wall_and_u_shape():
    cfg = load_config(ALIGNED)
    env = PandaPaperLikeEnv(ALIGNED, config=cfg, evaluation=True)
    checker = MuJoCoArmChecker.from_config(ALIGNED, config=cfg)
    planner = ReachabilitySubgoalPlanner(
        checker, cfg["task"]["workspace_low"], cfg["task"]["workspace_high"],
        obs_radius=cfg["task"]["obstacle_radius"], clearance=0.07, safety_margin=0.005, rrt_iters=600,
    )
    try:
        q_start = np.array(cfg["control"]["reset_qpos"][:7], dtype=float)
        goal = np.array([0.65, 0.02, 0.48])
        u_obs = np.array([
            [0.50, 0.01, 0.48],
            [0.50, 0.11, 0.48],
            [0.50, -0.09, 0.48],
            [0.44, 0.12, 0.48],
            [0.44, -0.10, 0.48],
        ])
        plan = planner.plan(q_start, goal, u_obs, seed=42)
        assert plan["feasible"] and len(plan["path_q"]) >= 2

        env.reset(
            seed=42,
            options={
                "num_obstacles": 5,
                "goal_position": goal,
                "obstacle_positions": u_obs,
                "blocked": False,
                "freeze_objects": True,
            },
        )
        traj = []
        for idx in range(len(plan["path_q"]) - 1):
            q0, q1 = plan["path_q"][idx], plan["path_q"][idx + 1]
            n = max(1, int(np.ceil(float(np.max(np.abs(q1 - q0))) / 0.04)))
            for u in np.linspace(0.0, 1.0, n, endpoint=False):
                traj.append((1.0 - u) * q0 + u * q1)
        traj.append(plan["path_q"][-1])

        reached = False
        collided = False
        for step_idx in range(250):
            env.data.ctrl[env.arm_actuators] = traj[min(step_idx, len(traj) - 1)]
            env.data.ctrl[env.gripper] = cfg["control"]["gripper_ctrl"]
            for _ in range(cfg["physics"]["n_substeps"]):
                import mujoco
                mujoco.mj_step(env.model, env.data)
                mujoco.mj_forward(env.model, env.data)
                collided = collided or env._native_collision()
            reached = reached or (float(np.linalg.norm(env.goal - env.tcp)) <= 0.10)
        assert reached and not collided
    finally:
        env.close()


def test_progress_monitor_stagnation_and_cooldown():
    mon = ProgressMonitor(window=5, min_progress=0.01, cooldown_steps=3)
    for _ in range(4):
        assert mon.update(0.30) is False
    assert mon.update(0.295) is True

    mon.notify_switch()
    for _ in range(3):
        assert mon.update(0.40) is False  # cooldown
    for _ in range(4):
        assert mon.update(0.40) is False  # window refilling (1..4)
    assert mon.update(0.40) is True       # window full (5) -> stagnant
