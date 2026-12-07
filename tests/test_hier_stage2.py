import csv
import json
import pickle
import subprocess

import numpy as np
import pytest
import yaml
from stable_baselines3 import SAC

from research.benchmark.eval_fixed import SCENES_PATH
from research.benchmark.eval_hier import validation_subset
from research.planner.joint_path import segment_free
from research.planner.waypoint import generate_candidate_waypoints
from sac_mujoco.algorithms.sac import LinearSchedule, build_agent
from sac_mujoco.config import ROOT, load_config
from sac_mujoco.envs.panda_hier import HIER_CONFIG, LAYOUTS, PLANNER_MODES, PandaHierEnv
from sac_mujoco.rewards import compute_reward
from train_panda_hier import AdaptiveCurriculumController

B0_ADAPTIVE_CONFIG = ROOT / "configs/panda_b0_adaptive.yaml"
V4_CONFIG = ROOT / "configs/panda_hier_v4.yaml"
EXP1_CONFIG = ROOT / "configs/panda_hier_exp1_buf600k.yaml"
SCENES = json.loads(SCENES_PATH.read_text())["scenes"]
ZERO = np.zeros(3)


def config(mode="geometric"):
    cfg = load_config(HIER_CONFIG)
    cfg["hierarchy"]["planner_mode"] = mode
    return cfg


def fixed_options(scene):
    return dict(layout=scene["layout"], num_obstacles=scene["num_obstacles"],
                obstacle_positions=scene["obstacle_positions"], goal_position=scene["goal_position"],
                freeze_objects=True)


def assert_obs(env, obs):
    assert obs.shape == env.observation_space.shape == (45,)
    assert obs.dtype == np.float32 and env.action_space.shape == (3,)
    np.testing.assert_array_equal(obs[12:15], (env.active_subgoal - env.tcp).astype(np.float32))
    np.testing.assert_array_equal(obs[6:9], (env.goal - env.tcp).astype(np.float32))


@pytest.mark.parametrize("mode", [None, "final_goal", "active_subgoal"])
def test_observation_goal_mode_across_reset_step_and_switch(mode, monkeypatch):
    cfg = config("reachability")
    if mode is not None:
        cfg["hierarchy"]["obs_goal_mode"] = mode
    options = dict(fixed_options(SCENES[0]), freeze_objects=False)
    with PandaHierEnv(config=cfg) as env:
        def plan(*args, **kwargs):
            return dict(feasible=True, source="candidate_ik", planning_time_ms=1.0,
                        subgoal_queue=[env.tcp + [0, 0, 0.20], env.goal.copy()])

        def check(obs, info, *, final):
            assert info["is_final_stage"] == final
            assert obs.shape == (45,) and obs.dtype == np.float32
            assert env.action_space.shape == (3,)
            assert np.any(env.goal_velocity)
            subgoal_relative = (env.active_subgoal - env.tcp).astype(np.float32)
            goal_relative = (env.goal - env.tcp).astype(np.float32)
            np.testing.assert_array_equal(obs[12:15], subgoal_relative)
            if mode == "active_subgoal" and not final:
                np.testing.assert_array_equal(obs[6:9], subgoal_relative)
                np.testing.assert_array_equal(obs[9:12], ZERO)
            else:
                np.testing.assert_array_equal(obs[6:9], goal_relative)
                np.testing.assert_array_equal(obs[9:12], env.goal_velocity.astype(np.float32))
            if final:
                np.testing.assert_array_equal(obs[6:9], obs[12:15])
            else:
                assert not np.array_equal(subgoal_relative, goal_relative)
            base_obs = env._observation()
            np.testing.assert_array_equal(obs[:6], base_obs[:6])
            np.testing.assert_array_equal(obs[15:], base_obs[15:])

        monkeypatch.setattr(env.planner, "plan", plan)
        obs, info = env.reset(seed=3, options=options)
        check(obs, info, final=False)
        obs, _, _, _, info = env.step(ZERO)
        check(obs, info, final=False)

        # Put the current TCP inside waypoint tolerance to force a switch on this step.
        env.subgoal_queue[0] = env.tcp.copy()
        env._activate_head()
        obs, _, _, _, info = env.step(ZERO)
        check(obs, info, final=True)
        assert info["reward_terms"]["waypoint_reach_bonus"] == 25.0

        monkeypatch.setattr(env.planner, "plan", lambda *args, **kwargs: dict(
            feasible=True, source="direct", planning_time_ms=1.0, subgoal_queue=[env.goal.copy()]))
        obs, info = env.reset(seed=3, options=options)
        check(obs, info, final=True)


def test_no_planner_tracks_dynamic_goal_without_waypoints(monkeypatch):
    expected = load_config(HIER_CONFIG)
    expected["description"] = "B0 (no-waypoint SAC) with identical adaptive curriculum to M4-v3"
    expected["hierarchy"].update(planner_mode="none", subgoal_reach_bonus=0.0, max_replans=0)

    def unexpected_call(*args, **kwargs):
        pytest.fail("The no-planner mode must skip waypoint planning and stagnation checks")

    scene = next(s for s in SCENES if s["layout"] == "wall")
    with PandaHierEnv(B0_ADAPTIVE_CONFIG) as env:
        assert env.config == expected
        monkeypatch.setattr("sac_mujoco.envs.panda_hier.generate_candidate_waypoints", unexpected_call)
        monkeypatch.setattr(env.planner, "plan", unexpected_call)
        monkeypatch.setattr(env.progress_monitor, "update", unexpected_call)
        obs, info = env.reset(seed=scene["seed"], options=dict(fixed_options(scene), freeze_objects=False))
        assert info["plan_source"] == "none"
        assert info["plan_feasible"] is True
        assert info["is_final_stage"] is True
        assert info["waypoint_active"] is False
        assert info["planning_time_ms"] == 0.0
        assert_obs(env, obs)
        np.testing.assert_array_equal(env.active_subgoal, env.goal)
        initial_goal = env.goal.copy()

        for _ in range(env.hierarchy["stagnation_window"] + 1):
            obs, _, _, _, info = env.step(ZERO)
            assert info["replan_count"] == info["subgoals_reached"] == 0
            assert info["planning_time_ms"] == 0.0
            assert info["is_final_stage"] is True
            assert info["waypoint_active"] is False
            assert info["reward_terms"]["waypoint_reach_bonus"] == 0.0
            np.testing.assert_array_equal(info["active_subgoal"], env.goal)
            np.testing.assert_array_equal(env.subgoal_queue, [env.goal])
            assert_obs(env, obs)
        assert not np.array_equal(env.goal, initial_goal)


@pytest.mark.parametrize("mode", [mode for mode in PLANNER_MODES if mode != "none"])
def test_wall_modes_and_physics(mode, monkeypatch):
    cfg = config(mode)
    cfg["hierarchy"].update(stagnation_window=2, stagnation_min_progress=1.0, stagnation_cooldown=1, max_replans=1)
    scene = next(s for s in SCENES if s["layout"] == "wall")
    with PandaHierEnv(config=cfg, evaluation=True) as env:
        if mode == "geometric":
            monkeypatch.setattr(env.planner, "plan", lambda *a, **kw: pytest.fail("Unexpected C-space plan"))
        assert env.planner.rrt_iters == 600
        assert env.checker.data is not env.data
        obs, info = env.reset(seed=scene["seed"], options=fixed_options(scene))
        assert_obs(env, obs)
        np.testing.assert_array_equal(env.subgoal_queue[-1], env.goal)
        if mode == "geometric":
            candidates = generate_candidate_waypoints(env.tcp, env.goal, scene["obstacle_positions"],
                                                      cfg["task"]["workspace_low"], cfg["task"]["workspace_high"])
            np.testing.assert_array_equal(candidates[0], env.active_subgoal)
            assert not info["is_final_stage"]
        assert info["blocked"] and info["layout"] == "wall" and info["planner_mode"] == mode
        assert info["planning_time_ms"] > 0
        initial_ms = info["planning_time_ms"]
        obs, _, _, _, info = env.step(np.array([0.5, 0.0, 0.0]))
        assert_obs(env, obs)
        assert env.data.time == pytest.approx(10 * 0.002)
        # A failed second plan uses the actual joint state and retains the final target.
        if mode == "reachability_stagnation":
            def failed_plan(q, goal, obstacles, *, seed):
                np.testing.assert_array_equal(q, env.data.qpos[env.qadr])
                np.testing.assert_array_equal(obstacles, env.obstacles[:env.num_obstacles])
                np.testing.assert_array_equal(goal, env.goal)
                return dict(feasible=False, source="rrt_failed", subgoal_queue=[], planning_time_ms=3.0)
            monkeypatch.setattr(env.planner, "plan", failed_plan)
        for _ in range(8):
            obs, _, _, _, info = env.step(ZERO)
            assert_obs(env, obs)
        replans = int(mode == "reachability_stagnation")
        assert info["replan_count"] == replans
        assert info["planning_time_ms"] == initial_ms + replans * 3
        if replans:
            assert info["is_final_stage"] and not info["plan_feasible"]


@pytest.mark.parametrize("collision", [False, True])
def test_subgoal_switch_reward_success_and_prior_contact(collision, monkeypatch):
    cfg = config("reachability")
    with PandaHierEnv(config=cfg) as env:
        monkeypatch.setattr(env.planner, "plan", lambda *a, **kw: dict(
            feasible=True, source="candidate_ik", planning_time_ms=1.0,
            subgoal_queue=[env.tcp.copy(), env.goal.copy()]))
        obs, _ = env.reset(seed=0, options=fixed_options(SCENES[0]))
        assert_obs(env, obs)
        old_head = env.active_subgoal.copy()
        monkeypatch.setattr(env, "_native_collision", lambda: collision)
        obs, reward, _, _, info = env.step(ZERO)
        assert_obs(env, obs)
        terms = info["reward_terms"]
        subdist = np.linalg.norm(old_head - env.tcp)
        assert terms["goal_distance"] == pytest.approx(-250 * subdist**2)
        assert terms["progress"] == pytest.approx(-6 * subdist)
        assert terms["waypoint_reach_bonus"] == (0 if collision else 25)
        assert terms["precision_bonus"] == 0
        assert reward == pytest.approx(0.1 * sum(terms.values()))
        assert not info["reached"] and not info["is_success"] and info["accuracy"] == 0
        assert info["is_final_stage"] and info["subgoals_reached"] == 1
        assert info["position_error"] == info["distance"] == env.prev_subgoal_distance

        # Move the true goal inside precision tolerance on the following control step.
        monkeypatch.setattr(env, "_native_collision", lambda: False)
        env.goal_base = env.tcp.copy()
        previous_goal_distance = info["distance"]
        for _ in range(2):
            obs, _, _, _, info = env.step(ZERO)
            assert_obs(env, obs)
            assert info["distance"] < 0.05 and info["reached"]
            assert info["is_success"] == (not collision)
            assert info["no_collision"] == (not collision)
            assert info["reward_terms"]["precision_bonus"] == 15
            assert info["reward_terms"]["goal_distance"] == pytest.approx(-250 * info["distance"]**2)
            assert info["reward_terms"]["progress"] == pytest.approx(6 * (previous_goal_distance - info["distance"]))
            assert info["reward_terms"]["waypoint_reach_bonus"] == 0
            previous_goal_distance = info["distance"]


@pytest.mark.parametrize("intermediate", [False, True])
def test_timeout_penalty_and_dynamic_goal(intermediate, monkeypatch):
    cfg = config("reachability")
    cfg["task"]["max_episode_steps"] = 1
    with PandaHierEnv(config=cfg) as env:
        def plan(*args, **kwargs):
            queue = [env.goal.copy()]
            if intermediate:
                queue.insert(0, env.tcp + [0, 0, 0.2])
            return dict(source="candidate_ik", feasible=True, subgoal_queue=queue, planning_time_ms=1)
        monkeypatch.setattr(env.planner, "plan", plan)
        env.reset(seed=3, options=dict(fixed_options(SCENES[0]), freeze_objects=False))
        obs, _, terminated, truncated, info = env.step(ZERO)
        assert truncated and not terminated
        assert_obs(env, obs)
        assert not np.array_equal(env.goal_base, env.goal)
        np.testing.assert_array_equal(env.subgoal_queue[-1], env.goal)
        assert info["reward_terms"]["giveup"] == pytest.approx(0 if intermediate else -40 * info["distance"])
        assert info["reward_terms"]["waypoint_reach_bonus"] == 0


def test_final_reach_threshold_and_late_contact(monkeypatch):
    with PandaHierEnv(config=config()) as env:
        env.reset(seed=9, options=fixed_options(SCENES[0]))
        for offset, expected in [(0.101, False), (0.099, True)]:
            env.goal_base = env.tcp + [offset, 0, 0]
            _, _, _, _, info = env.step(ZERO)
            assert (info["distance"] <= 0.10) == expected
            assert info["is_success"] == expected
            assert info["accuracy"] == 0 and not info["precision_event"]
        monkeypatch.setattr(env, "_native_collision", lambda: True)
        _, _, _, _, info = env.step(ZERO)
        assert info["reached"] and not info["is_success"] and not info["no_collision"]


@pytest.mark.parametrize(("intermediate", "steps"), [
    pytest.param(False, [(0.20, False, False), (0.09, False, True), (0.20, False, False),
                         (0.09, False, False)], id="first-entry-and-reentry"),
    pytest.param(False, [(0.20, True, False), (0.09, False, False)], id="prior-collision"),
    pytest.param(False, [(0.09, True, False), (0.09, False, False)], id="same-step-collision"),
    pytest.param(True, [(0.09, False, True), (0.09, False, False)], id="intermediate-waypoint"),
])
def test_clean_goal_first_bonus_events(intermediate, steps, monkeypatch):
    cfg = config("reachability" if intermediate else "none")
    cfg["reward"]["clean_goal_first_bonus"] = 30.0
    with PandaHierEnv(config=cfg) as env:
        monkeypatch.setattr(env.planner, "plan", lambda *a, **kw: dict(
            feasible=True, source="candidate_ik", planning_time_ms=1.0,
            subgoal_queue=[env.tcp + [0, 0, 0.20], env.goal.copy()]))
        env.reset(seed=0, options=fixed_options(SCENES[0]))
        for offset, collision, event in steps:
            monkeypatch.setattr(env, "_native_collision", lambda: collision)
            env.goal_base = env.tcp + [offset, 0, 0]
            _, reward, _, _, info = env.step(ZERO)
            assert (info["distance"] <= 0.10) == (offset < 0.10)
            assert info["collision"] is collision
            assert info["is_final_stage"] is not intermediate
            assert info["first_clean_goal_event"] is event
            assert info["reward_terms"]["clean_goal_first_bonus"] == (30.0 if event else 0.0)
            assert reward == pytest.approx(cfg["reward"]["scale"] * sum(info["reward_terms"].values()))


@pytest.mark.parametrize("bonus", [None, 0.0])
def test_clean_goal_first_bonus_preserves_disabled_reward_and_info(bonus):
    cfg = config("none")
    if bonus is not None:
        cfg["reward"]["clean_goal_first_bonus"] = bonus
    with PandaHierEnv(config=cfg) as env:
        env.reset(seed=0, options=fixed_options(SCENES[0]))
        env.goal_base = env.tcp + [0.09, 0, 0]
        previous_distance = env.previous_distance
        _, reward, _, _, info = env.step(ZERO)
        assert info["is_success"]
        assert "first_clean_goal_event" not in info
        assert "clean_goal_first_bonus" not in info["reward_terms"]
        expected = compute_reward(load_config(HIER_CONFIG)["reward"], distance=info["distance"],
                                  previous_distance=previous_distance, obstacle_distances=info["obstacle_distances"],
                                  collision=False, action=ZERO, previous_action=ZERO,
                                  precision_event=False, truncated=False, first_clean_goal_event=True)
        assert (reward, info["reward_terms"]) == expected


@pytest.mark.parametrize("bonus", [20.0, 2000.0])
def test_clean_goal_first_bonus_final_reward_floor_applies_after_bonus(bonus):
    cfg = config("none")
    cfg["reward"].update(clean_goal_first_bonus=bonus, step_clip_min=100.0)
    with PandaHierEnv(config=cfg) as env:
        env.reset(seed=0, options=fixed_options(SCENES[0]))
        env.goal_base = env.tcp + [0.09, 0, 0]
        _, reward, _, _, info = env.step(ZERO)
        assert info["first_clean_goal_event"]
        terms = info["reward_terms"]
        assert terms["clean_goal_first_bonus"] == bonus
        raw_reward = cfg["reward"]["scale"] * sum(terms.values())
        assert (raw_reward < cfg["reward"]["step_clip_min"]) == (bonus == 20.0)
        assert reward == pytest.approx(max(raw_reward, cfg["reward"]["step_clip_min"]))


@pytest.mark.parametrize("failure", [None, "ik", "segment"])
def test_failed_replan_checks_remaining_queue_against_live_scene(failure, monkeypatch):
    cfg = config("reachability_stagnation")
    cfg["hierarchy"]["retain_valid_queue_on_replan_failure"] = True
    joint_step = np.array([0.08, 0, 0, 0, 0, 0, 0])
    with PandaHierEnv(config=cfg) as env:
        monkeypatch.setattr(env.planner, "plan", lambda *a, **kw: dict(
            feasible=True, source="rrt_connect", planning_time_ms=1.0,
            subgoal_queue=[env.tcp + [0, 0, 0.20], env.tcp + [0, 0.20, 0], env.goal.copy()]))
        env.reset(seed=0, options=dict(fixed_options(SCENES[0]), freeze_objects=False))
        old_first, old_second, old_goal = env.subgoal_queue
        expected_rng = np.random.default_rng()
        expected_rng.bit_generator.state = env.np_random.bit_generator.state
        expected_seed = int(expected_rng.integers(2**31))
        checked_targets = []
        checked_segments = []
        synced_obstacles = []

        def failed_plan(q, goal, obstacles, *, seed):
            np.testing.assert_array_equal(q, env.data.qpos[env.qadr])
            np.testing.assert_array_equal(goal, env.goal)
            np.testing.assert_array_equal(obstacles, env.obstacles[:env.num_obstacles])
            assert seed == expected_seed
            return dict(feasible=False, source="rrt_failed", planning_time_ms=3.0, subgoal_queue=[])

        def solve_ik(target, q, *, safety_margin, seed):
            index = len(checked_targets)
            assert safety_margin == cfg["hierarchy"]["safety_margin"]
            assert seed == expected_seed + index + 1
            np.testing.assert_allclose(q, env.data.qpos[env.qadr] + index * joint_step)
            checked_targets.append(target.copy())
            return None if failure == "ik" and index == 2 else q + joint_step

        def in_collision(q, *, safety_margin):
            assert safety_margin == cfg["hierarchy"]["safety_margin"]
            travelled_steps = (q[0] - env.data.qpos[env.qadr][0]) / joint_step[0]
            return failure == "segment" and 2.1 < travelled_steps < 2.9

        def check_segment(q1, q2, collision_fn, *, max_step):
            assert max_step == 0.04
            index = len(checked_segments)
            np.testing.assert_allclose(q1, env.data.qpos[env.qadr] + index * joint_step)
            np.testing.assert_allclose(q2, q1 + joint_step)
            checked_segments.append((q1, q2))
            return segment_free(q1, q2, collision_fn, max_step=max_step)

        monkeypatch.setattr(env.planner, "plan", failed_plan)
        monkeypatch.setattr(env.progress_monitor, "update", lambda _: True)
        monkeypatch.setattr(env.planner.checker, "sync_obstacles", lambda obstacles: synced_obstacles.append(obstacles.copy()))
        monkeypatch.setattr(env.planner.checker, "solve_ik", solve_ik)
        monkeypatch.setattr(env.planner.checker, "in_collision", in_collision)
        monkeypatch.setattr("sac_mujoco.envs.panda_hier.segment_free", check_segment)
        _, _, _, _, info = env.step(ZERO)

        assert info["replan_count"] == 1
        assert env.np_random.bit_generator.state == expected_rng.bit_generator.state
        assert not np.array_equal(old_goal, env.goal)
        np.testing.assert_array_equal(checked_targets, [old_first, old_second, env.goal])
        np.testing.assert_array_equal(synced_obstacles, [env.obstacles[:env.num_obstacles]])
        assert len(checked_segments) == (2 if failure == "ik" else 3)
        if failure is None:
            assert info["plan_source"] == "rrt_connect" and info["plan_feasible"]
            assert info["planning_time_ms"] > 4.0 and not info["is_final_stage"]
            np.testing.assert_array_equal(info["active_subgoal"], old_first)
            np.testing.assert_array_equal(env.subgoal_queue, [old_first, old_second, env.goal])
        else:
            assert info["plan_source"] == "rrt_failed" and not info["plan_feasible"]
            assert info["is_final_stage"] and info["planning_time_ms"] == 4.0
            np.testing.assert_array_equal(env.subgoal_queue, [env.goal])


def test_failed_reset_plan_never_checks_previous_episode_queue(monkeypatch):
    cfg = config("reachability_stagnation")
    cfg["hierarchy"]["retain_valid_queue_on_replan_failure"] = True
    with PandaHierEnv(config=cfg) as env:
        monkeypatch.setattr(env.planner, "plan", lambda *a, **kw: dict(
            feasible=True, source="candidate_ik", planning_time_ms=1.0,
            subgoal_queue=[env.tcp + [0, 0, 0.20], env.goal.copy()]))
        _, info = env.reset(seed=0, options=fixed_options(SCENES[0]))
        assert info["plan_feasible"] and not info["is_final_stage"]

        def unexpected_recheck(*args, **kwargs):
            pytest.fail("Reset must not recheck a previous episode's queue")

        monkeypatch.setattr(env.planner.checker, "solve_ik", unexpected_recheck)
        monkeypatch.setattr(env.planner, "plan", lambda *a, **kw: dict(
            feasible=False, source="rrt_failed", planning_time_ms=3.0, subgoal_queue=[]))
        _, info = env.reset(seed=1, options=fixed_options(SCENES[0]))
        assert info["replan_count"] == 0 and info["planning_time_ms"] == 3.0
        assert info["plan_source"] == "rrt_failed" and not info["plan_feasible"]
        assert info["is_final_stage"]
        np.testing.assert_array_equal(env.subgoal_queue, [env.goal])


def test_hover_at_final_goal_suppresses_stagnation_replan():
    cfg = config("reachability_stagnation")
    cfg["hierarchy"].update(stagnation_window=2, stagnation_cooldown=1, max_replans=2)
    with PandaHierEnv(config=cfg) as env:
        options = dict(fixed_options(SCENES[0]), goal_position=env.start_tcp.copy())
        env.reset(seed=0, options=options)
        assert env.is_final_stage
        env.goal_base = env.tcp.copy()
        for _ in range(10):
            _, _, _, _, info = env.step(ZERO)
            assert info["distance"] <= 0.10
        assert info["replan_count"] == 0

        env.goal_base = env.tcp + [0.25, 0.0, 0.0]
        for _ in range(8):
            _, _, _, _, info = env.step(ZERO)
        assert info["replan_count"] >= 1


@pytest.mark.parametrize("explicit_zero", [False, True])
def test_stage3_static_train_disabled_spends_no_rng_draw(explicit_zero, monkeypatch):
    cfg = config("none")
    if explicit_zero:
        cfg["curriculum"]["stage3_static_train_probability"] = 0.0
    seed = 8
    with PandaHierEnv(config=cfg) as env:
        env.set_stage(3)
        reset_scene = env._reset_scene

        def check_rng(options, stage, layout, k):
            assert env.np_random.bit_generator.state == np.random.default_rng(seed).bit_generator.state
            assert "freeze_objects" not in options
            return reset_scene(options, stage, layout, k)

        monkeypatch.setattr(env, "_reset_scene", check_rng)
        env.reset(seed=seed, options={"layout": "normal", "num_obstacles": 1})
        assert env.dynamic


@pytest.mark.parametrize(("stage", "evaluation", "explicit", "frozen"), [
    pytest.param(3, False, {}, True, id="stage3-training"),
    pytest.param(2, False, {}, False, id="earlier-stage"),
    pytest.param(3, True, {}, False, id="evaluation"),
    pytest.param(3, False, {"freeze_objects": False}, False, id="explicit-dynamic"),
    pytest.param(3, False, {"freeze_objects": True}, True, id="explicit-frozen"),
    pytest.param(3, False, {"goal_position": SCENES[0]["goal_position"]}, False, id="explicit-goal"),
    pytest.param(3, False, {"obstacle_positions": SCENES[0]["obstacle_positions"]}, False, id="explicit-obstacles"),
])
def test_stage3_static_train_probability_one_respects_reset_options(stage, evaluation, explicit, frozen):
    cfg = config("none")
    cfg["curriculum"]["stage3_static_train_probability"] = 1.0
    options = dict(layout="normal", num_obstacles=1, **explicit)
    with PandaHierEnv(config=cfg, evaluation=evaluation) as env:
        env.set_stage(stage)
        env.reset(seed=8, options=options)
        assert env.dynamic is not frozen
        assert options == dict(layout="normal", num_obstacles=1, **explicit)
        if "goal_position" in explicit:
            np.testing.assert_array_equal(env.goal, explicit["goal_position"])
        if "obstacle_positions" in explicit:
            np.testing.assert_array_equal(env.obstacles[:env.num_obstacles], explicit["obstacle_positions"])
        goal = env.goal.copy()
        obstacles = env.obstacles.copy()
        env.step(ZERO)
        assert np.array_equal(env.goal, goal) == frozen
        assert np.array_equal(env.obstacles, obstacles) == frozen


@pytest.mark.parametrize(("layout", "narrow_tol", "switch_at_55mm"), [
    ("narrow_passage", 0.05, False), ("narrow_passage", None, True), ("normal", 0.05, True),
])
def test_narrow_intermediate_tolerance_leaves_final_success_at_10cm(layout, narrow_tol, switch_at_55mm, monkeypatch):
    cfg = config("reachability_stagnation")
    cfg["hierarchy"]["narrow_intermediate_tolerance"] = narrow_tol
    scene = next(s for s in SCENES if s["layout"] == layout)
    with PandaHierEnv(config=cfg) as env:
        monkeypatch.setattr(env.planner, "plan", lambda *a, **kw: dict(
            feasible=True, source="candidate_ik", planning_time_ms=1.0,
            subgoal_queue=[env.tcp + [0.055, 0, 0], env.goal.copy()]))
        env.reset(seed=0, options=fixed_options(scene))
        _, _, _, _, info = env.step(ZERO)
        assert info["is_final_stage"] is switch_at_55mm
        if not switch_at_55mm:
            env.subgoal_queue[0] = env.tcp + [0.049, 0, 0]
            env._activate_head()
            _, _, _, _, info = env.step(ZERO)
            assert info["is_final_stage"] and info["subgoals_reached"] == 1

        for offset, reached in [(0.101, False), (0.099, True)]:
            env.goal_base = env.tcp + [offset, 0, 0]
            _, _, _, _, info = env.step(ZERO)
            assert (info["distance"] <= 0.10) == reached
            assert info["is_final_stage"] and info["reached"] is reached


def test_curriculum_scene_geometry_and_seed_replay():
    with PandaHierEnv(config=config()) as env:
        for stage_idx, stage in enumerate(env.stages):
            env.set_curriculum(stage_idx / 4)
            for layout in ["normal", *stage["occluded_layouts"]]:
                for seed in (0, 8, 17):
                    obs, info = env.reset(seed=seed, options={"layout": layout})
                    assert info["curriculum_stage"] == stage_idx and info["layout"] == layout
                    assert info["blocked"] == (layout != "normal")
                    assert 1 <= env.num_obstacles <= stage["max_obstacles"]
                    assert stage["target_radius"][0] <= np.linalg.norm(env.goal - env.tcp) <= stage["target_radius"][1]
                    assert info["min_distance"] >= 0.08
                    pts = env.obstacles[:env.num_obstacles]
                    assert np.all(pts >= env.config["task"]["workspace_low"])
                    assert np.all(pts <= env.config["task"]["workspace_high"])
                    assert min(np.linalg.norm(pts - env.goal, axis=1)) >= 0.14
                    i, j = np.triu_indices(len(pts), 1)
                    assert np.all(np.linalg.norm(pts[i] - pts[j], axis=1) >= 0.12)
                replay, _ = env.reset(seed=seed, options={"layout": layout})
                np.testing.assert_array_equal(replay, obs)
        for k in (0, 6):
            with pytest.raises(ValueError, match="obstacles"):
                env.reset(options={"num_obstacles": k})
        for k in range(1, 6):
            _, info = env.reset(seed=2, options={"blocked": True, "num_obstacles": k})
            assert info["blocked"] and info["num_obstacles"] == k


def test_fixed_dev160_scene_replay():
    with PandaHierEnv(config=config(), evaluation=True) as env:
        for sc in SCENES:
            obs, info = env.reset(seed=sc["seed"], options=fixed_options(sc))
            np.testing.assert_array_equal(env.goal_base, sc["goal_position"])
            np.testing.assert_array_equal(env.obstacles[:env.num_obstacles], sc["obstacle_positions"])
            np.testing.assert_allclose(env.tcp, sc["start_tcp"], atol=1e-12)
            assert not env.dynamic and info["layout"] == sc["layout"]
            assert_obs(env, obs)


def test_controller_advance_hold_regress():
    controller = AdaptiveCurriculumController(config()["curriculum"])

    def update(step, normal=0.65, stage_blocked=None, stage_safe=0.80):
        return controller.update(step, normal_success=normal, blocked_success=0.0, no_collision_rate=0.40,
                                 stage_blocked_success=stage_blocked, stage_no_collision_rate=stage_safe)

    assert update(25000) == "hold"
    assert update(50000, normal=0.64) == "hold"
    assert update(50000) == "advance"
    assert controller.stage == 1
    assert update(100000, stage_blocked=0.29) == "hold"
    assert update(125000, stage_blocked=0.30) == "advance"
    assert controller.stage == 2
    assert update(175000, stage_blocked=0.30, stage_safe=0.49) == "hold"
    assert controller.stage == 2
    assert update(200000, stage_blocked=0.30, stage_safe=0.49) == "regress"
    assert controller.stage == 1
    assert [e["step"] for e in controller.curriculum_history] == [50000, 125000, 200000]


def test_controller_max_steps_cap_advance():
    controller = AdaptiveCurriculumController(config()["curriculum"])

    def update(step, normal=0.50, stage_blocked=0.10, stage_safe=0.80):
        return controller.update(step, normal_success=normal, blocked_success=0.0, no_collision_rate=0.40,
                                 stage_blocked_success=stage_blocked, stage_no_collision_rate=stage_safe)

    assert update(50000, normal=0.65, stage_blocked=None, stage_safe=0.80) == "advance"
    assert controller.stage == 1
    assert update(150000, stage_safe=0.80) == "hold"
    assert update(175000, stage_safe=0.55) == "hold"
    assert update(175000, stage_safe=0.60) == "advance_cap"
    assert controller.stage == 2
    assert controller.curriculum_history[-1]["decision"] == "advance_cap"
    assert update(300000, stage_safe=0.60) == "advance_cap"
    assert controller.stage == 3
    assert update(425000, stage_safe=0.80) == "hold"
    assert controller.stage == 3


def test_reward_proximity_floor_preserves_signed_safety_and_legacy_defaults():
    cfg = load_config(HIER_CONFIG)["reward"]
    args = dict(distance=0.3, previous_distance=0.3, obstacle_distances=[-0.08, 0.10],
                collision=True, action=ZERO, previous_action=ZERO, precision_event=False, truncated=False)
    legacy_reward, legacy_terms = compute_reward(cfg, **args)
    assert compute_reward(dict(cfg, obstacle_distance_floor=None, step_clip_min=None), **args) == (
        legacy_reward, legacy_terms)

    reward, terms = compute_reward(dict(cfg, obstacle_distance_floor=0.0), **args)
    proximity = -12 * (1 + (1 / 1.10)**26)
    assert terms == pytest.approx(dict(legacy_terms, obstacle_proximity=proximity))
    assert terms["safety"] == pytest.approx(-70 * (0.07 + 0.08))
    assert reward == pytest.approx(cfg["scale"] * sum(terms.values()))
    assert reward > legacy_reward

    args["obstacle_distances"] = [-1.0]
    with pytest.raises(ValueError, match="reciprocal domain"):
        compute_reward(cfg, **args)
    _, deep_terms = compute_reward(dict(cfg, obstacle_distance_floor=0.0), **args)
    assert deep_terms["obstacle_proximity"] == -12
    assert deep_terms["safety"] == pytest.approx(-70 * 1.07)


@pytest.mark.parametrize(("event", "term", "bonus"), [
    ("precision_event", "precision_bonus", 15.0),
    ("waypoint_reach_event", "waypoint_reach_bonus", 25.0),
])
def test_step_reward_floor_applies_after_scaling_and_bonuses(event, term, bonus):
    cfg = dict(load_config(V4_CONFIG)["reward"], waypoint_reach_bonus=25.0)
    args = dict(distance=0.04, previous_distance=0.04, obstacle_distances=[0.0] * 5,
                collision=False, action=np.ones(3), previous_action=ZERO,
                precision_event=False, truncated=False)
    reward, terms = compute_reward(cfg, **args)
    assert cfg["scale"] * sum(terms.values()) < cfg["step_clip_min"]
    assert reward == cfg["step_clip_min"]

    args[event] = True
    reward_with_bonus, bonus_terms = compute_reward(cfg, **args)
    assert bonus_terms == dict(terms, **{term: bonus})
    assert reward_with_bonus == pytest.approx(cfg["scale"] * sum(bonus_terms.values()))
    assert reward_with_bonus > reward

    args["obstacle_distances"] = [-0.08] * 5
    args["collision"] = True
    reward, terms = compute_reward(cfg, **args)
    assert terms[term] == bonus and cfg["scale"] * sum(terms.values()) < cfg["step_clip_min"]
    assert reward == cfg["step_clip_min"]


@pytest.mark.parametrize(("section", "key", "valid", "invalid"), [
    ("reward", "clean_goal_first_bonus", [0.0, 30.5], [-0.01, None]),
    ("curriculum", "stage3_static_train_probability", [0.0, 0.25, 1.0], [-0.01, 1.01, None]),
    ("hierarchy", "narrow_intermediate_tolerance", [None, 0.05], [-0.01, 0.0]),
])
def test_experiment_config_validation(section, key, valid, invalid, tmp_path):
    cfg = load_config(HIER_CONFIG)
    config_path = tmp_path / "config.yaml"
    for value in valid:
        cfg[section][key] = value
        config_path.write_text(yaml.safe_dump(cfg))
        assert load_config(config_path)[section][key] == value
    for value in [*invalid, True, "0.05", float("nan"), float("inf")]:
        cfg[section][key] = value
        config_path.write_text(yaml.safe_dump(cfg))
        with pytest.raises(ValueError, match=rf"{section}\.{key}"):
            load_config(config_path)


def test_exp1_config_changes_only_description_and_replay_buffer_size():
    expected = load_config(HIER_CONFIG)
    expected["description"] = "M4-v3 Exp-1: replay buffer 600k single-variable ablation for late-stage stability."
    expected["algorithms"]["sac"]["buffer_size"] = 600000
    assert load_config(EXP1_CONFIG) == expected


def test_sac_linear_schedule_decay_and_checkpoint_round_trip(tmp_path):
    cfg = load_config(V4_CONFIG)
    cfg["training"]["net_arch"] = [8]
    cfg["algorithms"]["sac"].update(buffer_size=16, learning_starts=1, batch_size=2)
    progress = [1.1, 1.0, 0.5, 0.0, -0.1]
    expected = [0.0003, 0.0003, 0.000175, 0.00005, 0.00005]
    with PandaHierEnv(V4_CONFIG, config=cfg) as env:
        agent = build_agent("sac", env, cfg, seed=0, device="cpu")
        schedule = agent.learning_rate
        assert isinstance(schedule, LinearSchedule)
        assert pickle.loads(pickle.dumps(schedule)) == schedule
        assert [agent.lr_schedule(p) for p in progress] == pytest.approx(expected)
        agent.learn(total_timesteps=4)
        for optimizer in (agent.actor.optimizer, agent.critic.optimizer, agent.ent_coef_optimizer):
            assert optimizer.param_groups[0]["lr"] == pytest.approx(expected[-1])
        obs, _ = env.reset(seed=0, options=fixed_options(SCENES[0]))
        checkpoint = tmp_path / "schedule.zip"
        agent.save(checkpoint)
        restored = SAC.load(checkpoint, device="cpu")
        assert restored.learning_rate == schedule
        assert [restored.lr_schedule(p) for p in progress] == pytest.approx(expected)
        np.testing.assert_array_equal(restored.predict(obs, deterministic=True)[0],
                                      agent.predict(obs, deterministic=True)[0])

        cfg["training"]["learning_rate_end"] = None
        constant = build_agent("sac", env, cfg, seed=0, device="cpu")
        assert constant.learning_rate == cfg["training"]["learning_rate"]
        assert [constant.lr_schedule(p) for p in progress] == [0.0003] * len(progress)


def run_cli(*args):
    return subprocess.run([ROOT / "scripts/python.sh", *args], cwd=ROOT, check=True,
                          text=True, capture_output=True, timeout=180).stdout


@pytest.mark.parametrize("config_path", [HIER_CONFIG, V4_CONFIG, B0_ADAPTIVE_CONFIG], ids=["legacy", "v4", "b0"])
def test_train_dry_and_smoke_and_eval_entrypoint(tmp_path, config_path):
    run = tmp_path / "run"
    train_args = ["train_panda_hier.py", "--config", config_path, "--output-dir", run]
    planner_mode = "none" if config_path == B0_ADAPTIVE_CONFIG else "reachability"
    dry = json.loads(run_cli(*train_args, "--dry-run", "--planner-mode", planner_mode, "--curriculum-mode", "fixed"))
    assert not dry["training_started"] and not run.exists()
    assert dry["config"]["hierarchy"]["planner_mode"] == planner_mode
    assert dry["config"]["curriculum"]["mode"] == "fixed" and len(dry["validation_scene_ids"]) == 48
    if config_path == V4_CONFIG:
        assert dry["config"]["hierarchy"]["obs_goal_mode"] == "active_subgoal"
        assert dry["config"]["algorithms"]["sac"]["buffer_size"] == 600000
        assert dry["config"]["training"]["learning_rate_end"] == pytest.approx(0.00005)
    run_cli(*train_args, "--smoke-test")
    result = json.loads((run / "result.json").read_text())
    monitor = run / "train.monitor.csv"
    assert monitor.is_file()
    with monitor.open() as stream:
        next(stream)  # SB3 metadata precedes the CSV header.
        episode_rows = list(csv.DictReader(stream))
    assert len(episode_rows) == 4
    progress = run / "logs/progress.csv"
    assert progress.is_file()
    with progress.open() as stream:
        assert {"train/ent_coef", "train/critic_loss"} <= set(next(csv.reader(stream)))
    rollout = result["rollout_summary"]
    assert rollout["episodes"] == rollout["last_window_episodes"] == 4
    assert rollout["mean_reward_last_20"] == pytest.approx(np.mean([float(row["r"]) for row in episode_rows]))
    assert result["device"] == "cpu" and result["actual_timesteps"] == 32 and result["learning_updates"] > 0
    assert sum(c["steps"] for c in result["layout_exposure"].values()) == 32
    assert sum(c["episodes"] for c in result["layout_exposure"].values()) == 4
    assert sum(c["steps"] for c in result["stage_exposure"].values()) == 32
    assert sum(c["episodes"] for c in result["stage_exposure"].values()) == 4
    assert result["curriculum_history"] == []
    assert [r["step"] for r in result["validation_history"]] == [16, 32]
    best = json.loads((run / "best_selection.json").read_text())
    assert best["selection_score"] == max(r["selection_score"] for r in result["validation_history"])
    subset = validation_subset(SCENES, 1)
    ids = [s["scene_id"] for s in subset]
    assert ids == json.loads((run / "manifest.json").read_text())["validation_scene_ids"]
    for v in result["validation_history"]:
        records = json.loads((run / f"validation_{v['step']}.json").read_text())["episodes"]
        assert [r["scene_id"] for r in records] == ids
        assert all(r["solvable"] for r in records)
        assert [r["layout"] for r in records] == list(LAYOUTS)
        assert v["event"] == "validation" and v["stage_blocked_success"] is None
        assert v["stage_no_collision_rate"] == records[0]["no_collision"]
        assert v["layout_success"] == {r["layout"]: float(r["success"]) for r in records}
        assert v["selection_score"] == pytest.approx(0.70 * v["blocked_success"] + 0.30 * v["normal_success"])
    assert (run / "sac_panda.zip").is_file()
    cases = tmp_path / "scenes.json"
    cases.write_text(json.dumps(dict(scenes=subset)))
    report = tmp_path / "eval.json"
    run_cli("research/benchmark/eval_hier.py", "--checkpoint", run / "sac_panda_best.zip",
            "--config", run / "effective_config.yaml", "--scenes", cases, "--output", report)
    data = json.loads(report.read_text())
    assert data["rrt_iters"] == 600 and data["summary"]["all_160"]["count"] == 4
    if config_path == B0_ADAPTIVE_CONFIG:
        assert data["planner_mode"] == "none"
        assert all(r["plan_source"] == "none" and r["replan_count"] == r["planning_time_ms"] == 0
                   for r in data["episodes"])
    assert data["summary"]["known_solvable_blocked"]["count"] == 3
    for layout in LAYOUTS:
        assert data["summary"][layout]["count"] == 1
    expected = json.loads((run / f"validation_{best['step']}.json").read_text())["episodes"]
    assert [r["final_distance"] for r in data["episodes"]] == pytest.approx([r["final_distance"] for r in expected])
