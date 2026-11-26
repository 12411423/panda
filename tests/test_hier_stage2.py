import csv
import json
import subprocess

import numpy as np
import pytest

from research.benchmark.eval_fixed import SCENES_PATH
from research.benchmark.eval_hier import validation_subset
from research.planner.waypoint import generate_candidate_waypoints
from sac_mujoco.config import ROOT, load_config
from sac_mujoco.envs.panda_hier import HIER_CONFIG, LAYOUTS, PLANNER_MODES, PandaHierEnv
from train_panda_hier import AdaptiveCurriculumController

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


@pytest.mark.parametrize("mode", PLANNER_MODES)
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


def run_cli(*args):
    return subprocess.run([ROOT / "scripts/python.sh", *args], cwd=ROOT, check=True,
                          text=True, capture_output=True, timeout=180).stdout


def test_train_dry_and_smoke_and_eval_entrypoint(tmp_path):
    run = tmp_path / "run"
    train_args = ["train_panda_hier.py", "--config", HIER_CONFIG, "--output-dir", run]
    dry = json.loads(run_cli(*train_args, "--dry-run", "--planner-mode", "reachability", "--curriculum-mode", "fixed"))
    assert not dry["training_started"] and not run.exists()
    assert dry["config"]["hierarchy"]["planner_mode"] == "reachability"
    assert dry["config"]["curriculum"]["mode"] == "fixed" and len(dry["validation_scene_ids"]) == 48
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
    assert data["summary"]["known_solvable_blocked"]["count"] == 3
    for layout in LAYOUTS:
        assert data["summary"][layout]["count"] == 1
    expected = json.loads((run / f"validation_{best['step']}.json").read_text())["episodes"]
    assert [r["final_distance"] for r in data["episodes"]] == pytest.approx([r["final_distance"] for r in expected])
