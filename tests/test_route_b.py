"""Unit tests for Route A (dense_xyz + clean_reach_step_bonus) and Route B (61D obs + 7D joint residual)."""
from __future__ import annotations

import numpy as np
import pytest

from sac_mujoco.algorithms.sac import build_agent
from sac_mujoco.config import load_config
from sac_mujoco.envs.panda_hier import HIER_CONFIG, PandaHierEnv


def test_clean_reach_step_bonus_rewards_only_collision_free_goal_steps(monkeypatch):
    cfg = load_config(HIER_CONFIG)
    cfg["reward"]["clean_reach_step_bonus"] = 15.0
    env = PandaHierEnv(HIER_CONFIG, config=cfg, evaluation=True)
    try:
        obs, _ = env.reset(seed=0, options=dict(layout="normal", num_obstacles=1, freeze_objects=True))
        assert obs.shape == (45,)
        env.subgoal_queue = [env.goal.copy()]
        env._activate_head()
        # Move goal right onto current TCP -> clean step inside 10cm gets bonus
        env.goal_base = env.tcp.copy()
        env.goal = env.tcp.copy()
        env.subgoal_queue[-1] = env.goal.copy()
        _, _, _, _, info = env.step(np.zeros(3))
        assert info["clean_reach_step_event"] is True
        assert info["reward_terms"]["clean_reach_step_bonus"] == pytest.approx(15.0)
        # Once ever_collision is True, bonus must be 0 even inside 10cm
        env.ever_collision = True
        _, _, _, _, info2 = env.step(np.zeros(3))
        assert info2["clean_reach_step_event"] is False
        assert info2["reward_terms"]["clean_reach_step_bonus"] == pytest.approx(0.0)
    finally:
        env.close()


def test_dense_xyz_waypoints_expands_candidate_path():
    cfg = load_config("configs/panda_hier_routeA1_dense_lr.yaml")
    env = PandaHierEnv("configs/panda_hier_routeA1_dense_lr.yaml", config=cfg, evaluation=True)
    try:
        obs, _ = env.reset(seed=42, options=dict(layout="u_shape", num_obstacles=5, freeze_objects=True))
        assert obs.shape == (45,)
        if env.plan_feasible and len(env.path_q) >= 2:
            assert len(env.subgoal_queue) >= 1
        obs, _, term, trunc, _ = env.step(np.zeros(3))
        assert obs.shape == (45,) and np.isfinite(obs).all()
        assert not term and not trunc
    finally:
        env.close()


def test_route_b1_full_arm_61d_obs_and_sac_smoke():
    cfg = load_config(HIER_CONFIG)
    cfg["hierarchy"]["obs_mode"] = "full_arm_61d"
    cfg["algorithms"]["sac"]["learning_starts"] = 2
    cfg["algorithms"]["sac"]["batch_size"] = 4
    cfg["algorithms"]["sac"]["buffer_size"] = 64
    env = PandaHierEnv(HIER_CONFIG, config=cfg, evaluation=False)
    try:
        assert env.observation_space.shape == (61,)
        assert env.action_space.shape == (3,)
        obs, _ = env.reset(seed=1)
        assert obs.shape == (61,) and np.isfinite(obs).all()
        agent = build_agent("sac", env, cfg, seed=0, device="cpu")
        agent.learn(total_timesteps=4)
        act, _ = agent.predict(obs, deterministic=True)
        assert act.shape == (3,)
    finally:
        env.close()


def test_route_b2_joint_residual_7d_and_sac_smoke():
    cfg = load_config(HIER_CONFIG)
    cfg["hierarchy"]["control_mode"] = "joint_residual_7d"
    cfg["hierarchy"]["residual_scale"] = 0.04
    cfg["hierarchy"]["safety_shield"] = True
    cfg["algorithms"]["sac"]["learning_starts"] = 2
    cfg["algorithms"]["sac"]["batch_size"] = 4
    cfg["algorithms"]["sac"]["buffer_size"] = 64
    env = PandaHierEnv(HIER_CONFIG, config=cfg, evaluation=False)
    try:
        assert env.observation_space.shape == (68,)
        assert env.action_space.shape == (7,)
        obs, _ = env.reset(seed=2)
        assert obs.shape == (68,) and np.isfinite(obs).all()
        for _ in range(5):
            obs, rew, term, trunc, info = env.step(np.zeros(7))
            assert obs.shape == (68,) and np.isfinite(obs).all() and np.isfinite(rew)
            assert not term
        assert info["replan_count"] <= 1  # cooldown prevents replan spam
        agent = build_agent("sac", env, cfg, seed=0, device="cpu")
        agent.learn(total_timesteps=4)
        act, _ = agent.predict(obs, deterministic=True)
        assert act.shape == (7,)
    finally:
        env.close()


def test_learning_rate_final_typo_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    txt = HIER_CONFIG.read_text().replace("  learning_rate: 0.0003\n", "  learning_rate: 0.0003\n  learning_rate_final: 0.0001\n")
    p.write_text(txt)
    with pytest.raises(ValueError, match="learning_rate_end"):
        load_config(p)
