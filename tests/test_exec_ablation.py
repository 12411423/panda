from collections import Counter, defaultdict
import json
import sys

import numpy as np
import pytest

from research.benchmark import eval_exec_ablation as ablation
from research.benchmark.scenes import OUT_PATH, generate_fixed_benchmark
from research.planner.joint_path import extract_tcp_subgoals
from sac_mujoco.envs.panda_hier import LAYOUTS, PandaHierEnv


def test_default_generation_matches_development_scenes(tmp_path):
    # One per layout exercises both historical random streams and the prescreen.
    generated = generate_fixed_benchmark(tmp_path / "dev_test.json", per_layout=1)
    archived = json.loads(OUT_PATH.read_text())
    assert generated["benchmark_name"] == archived["benchmark_name"]
    assert generated["total_scenes"] == 4
    original = {s["scene_id"]: s for s in archived["scenes"]}
    for actual in generated["scenes"]:
        expected = original[actual["scene_id"]]
        assert actual["seed"] == expected["seed"]
        for key in ("goal_position", "obstacle_positions", "start_qpos", "start_tcp"):
            np.testing.assert_allclose(actual[key], expected[key], atol=1e-12, rtol=0)
        assert actual["solvable"] == expected["solvable"]
        assert actual["rrt_prescreen"]["iterations"] == expected["rrt_prescreen"]["iterations"]


def test_heldout_scenes_are_independent():
    heldout = json.loads(ablation.HELDOUT_SCENES.read_text())
    development = json.loads(OUT_PATH.read_text())["scenes"]
    scenes = heldout["scenes"]
    assert heldout["seed"] == 20261207 and heldout["id_prefix"] == "ho_"
    assert heldout["total_scenes"] == len(scenes) == 160
    ids = {scene["scene_id"] for scene in scenes}
    assert len(ids) == 160 and all(scene_id.startswith("ho_") for scene_id in ids)
    assert ids.isdisjoint(scene["scene_id"] for scene in development)
    assert {scene["seed"] for scene in scenes}.isdisjoint(scene["seed"] for scene in development)
    assert {tuple(scene["goal_position"]) for scene in scenes}.isdisjoint(
        tuple(scene["goal_position"]) for scene in development)
    assert Counter(scene["layout"] for scene in scenes) == dict.fromkeys(LAYOUTS, 40)
    for layout in LAYOUTS:
        assert heldout["summary_by_layout"][layout]["solvable_count"] == sum(
            scene["solvable"] for scene in scenes if scene["layout"] == layout)


@pytest.mark.parametrize("source", ["candidate_ik", "rrt_connect"])
def test_dense_xyz_replaces_planned_queue_with_fk_samples(source, monkeypatch):
    cfg = ablation.ARCHIVE / "exp4_buf600k_static25/effective_config.yaml"
    scene = json.loads(ablation.HELDOUT_SCENES.read_text())["scenes"][0]
    options = {key: scene[key] for key in ("layout", "goal_position", "obstacle_positions", "num_obstacles")}
    with ablation.ExecutionAblationEnv(cfg, ablation.DENSE_XYZ) as env:
        def plan(q, goal, obstacles, *, seed):
            midpoint = q + np.array([0.5, 0, 0, 0, 0, 0, 0])
            endpoint = q + np.array([1.0, 0, 0, 0, 0, 0, 0])
            return dict(feasible=True, source=source, planning_time_ms=0.0,
                        subgoal_queue=[env.checker.fk_tcp(midpoint), goal.copy()],
                        path_q=[q, midpoint, endpoint])

        monkeypatch.setattr(env, "_original_plan", plan)
        obs, _ = env.reset(seed=scene["seed"], options=dict(options, freeze_objects=True))
        expected = extract_tcp_subgoals(env.path_q, env.checker, min_spacing=0.08)
        assert len(expected) > 2
        np.testing.assert_array_equal(env.subgoal_queue, [*expected[:-1], env.goal])
        np.testing.assert_allclose(obs[12:15], expected[0] - env.tcp, atol=1e-7, rtol=0)


def test_b3_exhausts_budget_and_holds_on_no_feasible_path(monkeypatch):
    cfg = ablation.ARCHIVE / "exp4_buf600k_static25/effective_config.yaml"
    scene = json.loads(ablation.HELDOUT_SCENES.read_text())["scenes"][0]
    options = {key: scene[key] for key in ("layout", "goal_position", "obstacle_positions", "num_obstacles")}
    with ablation.ExecutionAblationEnv(cfg, ablation.B3) as env:
        snapshots = []

        def fail_plan(q, goal, obstacles, *, seed):
            np.testing.assert_array_equal(q, env.data.qpos[env.qadr])
            snapshots.append((goal.copy(), obstacles.copy()))
            return dict(feasible=False, source="rrt_failed", planning_time_ms=1.0, subgoal_queue=[], path_q=[])

        monkeypatch.setattr(env, "_original_plan", fail_plan)
        env.reset(seed=scene["seed"], options=dict(options, freeze_objects=False))
        for step in range(1, 7):
            q = env.data.qpos[env.qadr].copy()
            _, _, _, truncated, info = env.step(np.ones(3))
            assert not truncated
            assert info["replan_count"] == min(step, 4)
            assert info["physics_time"] == pytest.approx(0.02 * step)
            np.testing.assert_array_equal(env.data.ctrl[env.arm_actuators], q)
        assert len(env.planner_seeds) == len(snapshots) == 5
        assert info["planning_time_ms"] == 5.0
        assert not np.array_equal(snapshots[1][0], snapshots[-1][0])
        assert not np.array_equal(snapshots[1][1], snapshots[-1][1])


def test_paired_cli_uses_identical_motion_at_every_substep(monkeypatch, tmp_path):
    heldout = json.loads(ablation.HELDOUT_SCENES.read_text())["scenes"]
    scenes = [next(s for s in heldout if s["layout"] == layout and s["solvable"])
              for layout in ("u_shape", "narrow_passage")]
    scene_path = tmp_path / "smoke_scenes.json"
    scene_path.write_text(json.dumps({"scenes": scenes + heldout[:1]}))
    report = tmp_path / "ablation.json"
    traces = defaultdict(list)
    resets = []
    native_objects_at = PandaHierEnv._objects_at
    native_reset = ablation.ExecutionAblationEnv.reset

    def trace_reset(env, *, seed, options):
        env.trace_key = (env.method, seed, options["freeze_objects"])
        obs, info = native_reset(env, seed=seed, options=options)
        resets.append((env.trace_key, env.data.qpos[env.qadr].copy(),
                       env.goal_phase.copy(), env.obstacle_phase.copy()))
        assert env.planner.rrt_iters == 600 and env.hierarchy["max_replans"] == 4
        return obs, info

    def trace_objects(env, time):
        native_objects_at(env, time)
        if time > 0:
            traces[env.trace_key].append(np.r_[time, env.goal, env.obstacles[:env.num_obstacles].ravel()])

    monkeypatch.setattr(ablation.ExecutionAblationEnv, "reset", trace_reset)
    monkeypatch.setattr(PandaHierEnv, "_objects_at", trace_objects)
    monkeypatch.setattr(sys, "argv", ["eval_exec_ablation", "--scenes", str(scene_path),
                                      "--output", str(report), "--regimes", "static,dynamic", "--limit", "2"])
    ablation.main()
    payload = json.loads(report.read_text())
    assert payload["horizon_steps"] == 250
    assert len(traces) == len(resets) == 24
    for frozen, regime in ((True, "static"), (False, "dynamic")):
        results = payload["results"][regime]
        assert tuple(results) == ablation.METHODS
        for index, scene in enumerate(scenes):
            seed = scene["seed"]
            reference = np.asarray(traces[(ablation.B0, seed, frozen)])
            assert reference.shape == (2500, 4 + 3 * scene["num_obstacles"])
            np.testing.assert_allclose(reference[:, 0], np.arange(1, 2501) * 0.002, atol=1e-12, rtol=0)
            static_trace = np.asarray(traces[(ablation.B0, seed, True)])
            if not frozen:
                assert np.ptp(reference[:, 1:4], axis=0).max() > 0.01
                assert np.ptp(reference[:, 4:], axis=0).max() > 0.01
                assert not np.allclose(reference[:, 1:], static_trace[:, 1:])
            longest_seeds = []
            for method, result in results.items():
                assert len(result["episodes"]) == result["summary"]["all_160"]["count"] == 2
                assert result["summary"][scene["layout"]]["count"] == 1
                row = result["episodes"][index]
                assert row["scene_id"] == scene["scene_id"] and row["steps"] == 250
                assert row["physics_time"] == pytest.approx(5.0)
                assert 0 <= row["replan_count"] <= 4
                assert row["planning_time_ms"] >= 0
                assert 0 <= row["step_latency_ms_p50"] <= row["step_latency_ms_p95"]
                assert row["success"] == (row["reach"] and row["no_collision"])
                assert (row["first_reach_step"] is not None) == row["reach"]
                seeds = row["planner_seeds"]
                if method == ablation.B0:
                    assert not seeds and row["replan_count"] == 0
                else:
                    assert len(seeds) == row["replan_count"] + 1
                    common = min(len(seeds), len(longest_seeds))
                    assert seeds[:common] == longest_seeds[:common]
                    longest_seeds = max((seeds, longest_seeds), key=len)
                np.testing.assert_allclose(traces[(method, seed, frozen)], reference, atol=1e-12, rtol=0)
                np.testing.assert_allclose(row["goal_pos"], reference[-1, 1:4], atol=1e-6, rtol=0)
                np.testing.assert_allclose(np.ravel(row["obstacle_pos"]), reference[-1, 4:], atol=1e-6, rtol=0)
    for scene in scenes:
        initial_states = [(q, goal_phase, obstacle_phase) for key, q, goal_phase, obstacle_phase in resets
                          if key[1] == scene["seed"]]
        for q, goal_phase, obstacle_phase in initial_states:
            np.testing.assert_array_equal(q, scene["start_qpos"])
            np.testing.assert_array_equal(goal_phase, initial_states[0][1])
            np.testing.assert_array_equal(obstacle_phase, initial_states[0][2])
