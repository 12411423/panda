import mujoco
import numpy as np
import pytest

from sac_mujoco.algorithms.sac import build_agent
from sac_mujoco.config import DEFAULT_CONFIG, ROOT, load_config
from sac_mujoco.envs.panda_paper_like import PandaPaperLikeEnv
from sac_mujoco.evaluation import evaluate_agent
from sac_mujoco.rewards import compute_reward

ALIGNED = ROOT / "configs/panda_v14_aligned.yaml"


def test_franka_ready_pose_matches_guide_tcp():
    env = PandaPaperLikeEnv(ALIGNED)
    try:
        env.reset(seed=0, options={"num_obstacles": 0})
        np.testing.assert_allclose(env.tcp, [0.307, 0.0, 0.487], atol=1e-3)
        np.testing.assert_array_equal(env.data.qpos, env.config["control"]["reset_qpos"])
        np.testing.assert_array_equal(env.data.qvel, np.zeros(env.model.nv))
        np.testing.assert_array_equal(env.data.ctrl[env.arm_actuators], env.data.qpos[env.qadr])
        assert env.comparison_metadata()["reset_pose"] == "custom_qpos"
    finally:
        env.close()


def test_preserve_wrist_gains_keeps_official_wrist_and_updates_proximal_joints():
    env = PandaPaperLikeEnv(ALIGNED)
    try:
        kp = [4500] * 4 + [2000] * 3
        kd = [450] * 4 + [200] * 3
        np.testing.assert_array_equal(env.model.actuator_gainprm[env.arm_actuators, 0], kp)
        np.testing.assert_array_equal(-env.model.actuator_biasprm[env.arm_actuators, 1], kp)
        np.testing.assert_array_equal(-env.model.actuator_biasprm[env.arm_actuators, 2], kd)
    finally:
        env.close()


def test_aligned_workspace_scatter_satisfies_all_clearances_across_50_resets():
    env = PandaPaperLikeEnv(ALIGNED, evaluation=True)
    try:
        env.set_curriculum(1.0)
        for idx in range(50):
            k = (idx % 5) + 1
            _, info = env.reset(seed=100 + idx, options={"num_obstacles": k})
            assert not info["blocked"]
            active_obs = env.obstacle_base[:k]
            assert np.min(np.linalg.norm(active_obs - env.goal_base, axis=1)) >= 0.16 - 1e-9
            assert env._distances().min() >= 0.08 - 1e-9
            if k >= 2:
                diffs = active_obs[:, None, :] - active_obs[None, :, :]
                dists = np.linalg.norm(diffs, axis=-1)
                np.fill_diagonal(dists, np.inf)
                assert np.min(dists) >= 0.12 - 1e-9
    finally:
        env.close()


def test_per_step_precision_bonus_requires_collision_free_steps():
    cfg = load_config(ALIGNED)
    cfg["task"]["max_episode_steps"] = 4
    env = PandaPaperLikeEnv(ALIGNED, config=cfg, scenario="static_goal_no_obstacles")
    try:
        env.reset(seed=0, options={"num_obstacles": 0})
        goal = env.tcp.copy()
        env.reset(seed=0, options={"goal_position": goal, "num_obstacles": 0, "freeze_objects": True})
        for _ in range(2):
            _, _, _, _, info = env.step(np.zeros(3))
            assert info["distance"] <= 0.05
            assert not info["collision"]
            assert info["precision_event"]
            assert info["reward_terms"]["precision_bonus"] == 15.0

        hand = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        geom = next(g for g in env.robot_geoms if env.model.geom_bodyid[g] == hand)
        center = env.data.geom_xpos[geom].copy()
        env.reset(
            seed=0,
            options={
                "goal_position": goal,
                "num_obstacles": 1,
                "obstacle_positions": [center],
                "allow_initial_collision": True,
                "freeze_objects": True,
            },
        )
        _, _, _, _, coll_step = env.step(np.zeros(3))
        assert coll_step["distance"] <= 0.05
        assert coll_step["collision"]
        assert not coll_step["precision_event"]
        assert coll_step["reward_terms"]["precision_bonus"] == 0.0
    finally:
        env.close()


def test_two_stage_waypoint_reward_terms_and_discount():
    cfg = load_config(ALIGNED)
    cfg["reward"].update(waypoint_progress=10.0, waypoint_reach_bonus=25.0, waypoint_goal_discount=0.25)
    base_val, base_terms = compute_reward(
        cfg["reward"],
        distance=0.30,
        previous_distance=0.30,
        obstacle_distances=[0.2],
        collision=False,
        action=np.zeros(3),
        previous_action=np.zeros(3),
        precision_event=False,
        truncated=False,
        waypoint_progress=0.05,
        waypoint_reach_event=True,
        goal_distance_multiplier=0.25,
    )
    assert base_terms["goal_distance"] == pytest.approx(-500.0 * 0.5 * 0.25 * 0.30**2)
    assert base_terms["waypoint_progress"] == pytest.approx(0.5)
    assert base_terms["waypoint_reach_bonus"] == pytest.approx(25.0)
    assert base_val == pytest.approx(sum(base_terms.values()) * 0.1)


@pytest.mark.parametrize("collision_at_waypoint", [False, True])
def test_waypoint_rewards_switch_to_full_goal_weight_after_arrival(monkeypatch, collision_at_waypoint):
    cfg = load_config(ALIGNED)
    cfg["reward"].update(waypoint_progress=10.0, waypoint_reach_bonus=25.0, waypoint_goal_discount=0.25)
    env = PandaPaperLikeEnv(ALIGNED, config=cfg, evaluation=True)
    try:
        _, info = env.reset(seed=0, options={"num_obstacles": 2, "blocked": True, "freeze_objects": True})
        assert info["waypoint_active"]
        # Put the waypoint just beyond the tolerance so two small moves cross it.
        env.waypoint = env.tcp + np.array([0.074, 0.0, 0.0])
        action = np.array([0.2, 0.0, 0.0])

        for reaching in (False, True):
            before = np.linalg.norm(env.waypoint - env.tcp)
            with monkeypatch.context() as patch:
                if reaching and collision_at_waypoint:
                    patch.setattr(env, "_native_collision", lambda: True)
                _, reward, _, _, info = env.step(action)
            progress = before - np.linalg.norm(env.waypoint - env.tcp)
            terms = info["reward_terms"]
            assert info["waypoint_active"] is (not reaching)
            assert info["collision"] is (reaching and collision_at_waypoint)
            assert progress > 0
            assert terms["waypoint_progress"] == pytest.approx(10.0 * progress)
            assert terms["waypoint_reach_bonus"] == (25.0 if reaching and not info["collision"] else 0.0)
            assert terms["goal_distance"] == pytest.approx(-500.0 * 0.5 * 0.25 * info["distance"]**2)
            assert reward == pytest.approx(sum(terms.values()) * 0.1)

        _, _, _, _, info = env.step(action)
        terms = info["reward_terms"]
        assert not info["waypoint_active"]
        assert terms["waypoint_progress"] == 0.0
        assert terms["waypoint_reach_bonus"] == 0.0
        assert terms["goal_distance"] == pytest.approx(-500.0 * 0.5 * info["distance"]**2)
    finally:
        env.close()


def test_sac_build_agent_supports_auto_and_legacy_target_entropy():
    cfg_aligned = load_config(ALIGNED)
    cfg_legacy = load_config(DEFAULT_CONFIG)
    env_aligned = PandaPaperLikeEnv(ALIGNED, config=cfg_aligned)
    env_legacy = PandaPaperLikeEnv(DEFAULT_CONFIG, config=cfg_legacy)
    try:
        agent_auto = build_agent("sac", env_aligned, cfg_aligned, seed=0, device="cpu")
        assert agent_auto.target_entropy == -3.0
        agent_legacy = build_agent("sac", env_legacy, cfg_legacy, seed=0, device="cpu")
        assert agent_legacy.target_entropy == pytest.approx(-0.6)
    finally:
        env_aligned.close()
        env_legacy.close()


def test_evaluation_force_unblocked_normal_and_blocked_only_separation():
    class ZeroAgent:
        def predict(self, obs, deterministic):
            return np.zeros(3, dtype=np.float32), None

    cfg = load_config(ALIGNED)
    cfg["task"]["max_episode_steps"] = 2
    cfg["curriculum"]["stages"][2]["blocked_probability"] = 1.0
    normal = evaluate_agent(ZeroAgent(), ALIGNED, config=cfg, episodes=2, seed_start=100, obstacle_counts=(2, 3), blocked_only=False)
    assert normal["force_unblocked_normal"] is True
    assert all(g["blocked_episodes"] == 0 for g in normal["groups"])

    blocked = evaluate_agent(ZeroAgent(), ALIGNED, config=cfg, episodes=2, seed_start=100, obstacle_counts=(2, 3), blocked_only=True)
    assert all(g["blocked_episodes"] == 2 for g in blocked["groups"])
