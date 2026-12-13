from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from research.benchmark import eval_route_b_formal as formal
from sac_mujoco.config import ROOT, load_config
from sac_mujoco.envs.panda_hier import PandaHierEnv
from scripts import run_p1_p2_p3 as stage5


def test_formal_cli_pairs_every_physics_substep(monkeypatch, tmp_path):
    heldout = json.loads(formal.default_heldout_path().read_text())["scenes"]
    scenes = [next(s for s in heldout if s["layout"] == layout and s["solvable"])
              for layout in ("u_shape", "narrow_passage")]
    methods = ("B3_online", "B0_61D_H8", "B1_H8", "B1_H8_cap04", "B2_res015")
    speeds = ("0x", "2x")
    scene_path = tmp_path / "scenes.json"
    scene_path.write_text(json.dumps({"scenes": scenes + heldout[:1]}))
    output = tmp_path / "formal.json"
    traces = []
    native_objects_at = PandaHierEnv._objects_at
    native_episode = formal._episode

    def trace_episode(env, *args, **kwargs):
        traces.append(([], []))
        assert env.planner.rrt_iters == 600
        assert env.hierarchy["max_replans"] == 4
        return native_episode(env, *args, **kwargs)

    def trace_objects(env, time):
        native_objects_at(env, time)
        if time <= 0:
            return
        objects, commands = traces[-1]
        if len(objects) % 10 == 0:
            commands.append(np.max(np.abs(env.data.ctrl[env.arm_actuators] - env.data.qpos[env.qadr])))
        objects.append(np.r_[time, env.goal, env.obstacles[:env.num_obstacles].ravel()])

    monkeypatch.setattr(formal, "_episode", trace_episode)
    monkeypatch.setattr(PandaHierEnv, "_objects_at", trace_objects)
    monkeypatch.setattr(sys, "argv", ["eval_route_b_formal", "--scenes", str(scene_path), "--output", str(output),
                                      "--speeds", ",".join(speeds), "--methods", ",".join(methods), "--limit", "2"])
    formal.main()

    payload = json.loads(output.read_text())
    assert payload["horizon_steps"] == 250 and payload["physics_substeps"] == 10
    assert payload["scenes_sha256"] == sha256(scene_path.read_bytes()).hexdigest()
    assert payload["speeds"] == list(speeds) and payload["methods"] == list(methods)
    references = {}
    for (method, speed, index), (objects, commands) in zip(product(methods, speeds, range(2)), traces, strict=True):
        result = payload["results"][speed][method]
        row = result["episodes"][index]
        scene = scenes[index]
        assert row["scene_id"] == scene["scene_id"] and row["steps"] == 250
        assert row["physics_time"] == pytest.approx(5.0)
        np.testing.assert_allclose(np.asarray(objects)[:, 0], np.arange(1, 2501) * 0.002, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(objects, references.setdefault((speed, index), objects))
        if speed == "2x":
            assert np.ptp(np.asarray(objects)[:, 1:4], axis=0).max() > 0.01
            assert np.ptp(np.asarray(objects)[:, 4:], axis=0).max() > 0.01
        else:
            assert np.ptp(np.asarray(objects)[:, 1:], axis=0).max() == 0
        assert len(row["planner_seeds"]) == row["replan_count"] + 1 <= 5
        assert row["success"] == (row["reach"] and row["no_collision"])
        assert row["post_reach_collision"] == (row["clean_reach_ever"] and not row["no_collision"])
        assert 0 <= row["init_planning_time_ms"] <= row["planning_time_ms"]
        summary = result["summary"]["known_solvable_blocked"]
        assert summary["count"] == 2
        assert summary["post_reach_collision_count"] == sum(r["post_reach_collision"] for r in result["episodes"])
        for metrics in (row, summary):
            assert 0 < metrics["step_latency_ms_p50"] <= metrics["step_latency_ms_p95"]
            assert metrics["step_latency_ms_p95"] <= metrics["step_latency_ms_p99"] <= metrics["step_latency_ms_max"]
            assert 0 <= metrics["deadline_20ms_miss_rate"] <= 1

        if method == "B0_61D_H8":
            assert result["parameters"]["direct_observation"] is True
        if method in ("B3_online", "B1_H8_cap04"):
            assert len(commands) == 250
            assert max(commands) <= 0.04 + 1e-12
        if method == "B1_H8_cap04":
            assert row["max_joint_target_delta_rad"] == max(commands)
        if method == "B2_res015":
            assert "residual_cancel_rate" in row
            assert summary["residual_projection_step_count"] > 0
            assert 0 <= summary["residual_full_cancel_rate"] <= summary["residual_cancel_rate"] <= 1
            assert np.isfinite(summary["residual_proj_ratio_mean"])


def test_handoff_applies_cap_before_safety_check(monkeypatch):
    cfg = formal.B1_ARCHIVE / "effective_config.yaml"
    scene = json.loads(formal.default_heldout_path().read_text())["scenes"][0]
    options = {k: scene[k] for k in ("layout", "goal_position", "num_obstacles", "obstacle_positions")}
    with formal.CappedHandoffEnv(cfg, formal.ORIGINAL, handoff_mode="8cm") as env:
        env.reset(seed=scene["seed"], options=options)
        q = env.data.qpos[env.qadr].copy()
        env.goal = env.tcp.copy()
        env.data.ctrl[env.arm_actuators] = q + np.array([0.12, -0.06, 0, 0, 0, 0, 0])
        checked = []

        def accept(q_curr, target):
            checked.append(target - q_curr)
            return True

        monkeypatch.setattr(env, "_safe_segment", accept)
        env._select_joint_target()
        np.testing.assert_allclose(checked, [[0.04, -0.02, 0, 0, 0, 0, 0]], atol=1e-12)
        assert env.max_joint_target_delta_rad == pytest.approx(0.04)


@pytest.mark.parametrize("shield", [False, True])
def test_observed_residual_matches_native_control(shield):
    config_path = formal.B2_ARCHIVE / "effective_config.yaml"
    config = load_config(config_path)
    config["hierarchy"].update(residual_scale=0.015, safety_shield=shield)
    scene = json.loads(formal.default_heldout_path().read_text())["scenes"][0]
    options = {k: scene[k] for k in ("layout", "goal_position", "num_obstacles", "obstacle_positions")}
    action = np.linspace(-0.75, 0.75, 7)
    with (PandaHierEnv(config_path, config=config, evaluation=True) as native,
          formal.ObservedResidualEnv(config_path, load_config(config_path)) as observed):
        observed.residual_scale = 0.015
        observed.safety_shield = shield
        for env in (native, observed):
            env.reset(seed=scene["seed"], options=options)
        q = native.data.qpos[native.qadr].copy()
        native.step(action)
        observed.step(action)
        assert observed.valid_nominal is not None
        command = native.data.ctrl[native.arm_actuators]
        np.testing.assert_allclose(observed.valid_nominal, command - q - 0.015 * action, atol=1e-12)
        np.testing.assert_array_equal(observed.data.ctrl, native.data.ctrl)
        np.testing.assert_array_equal(observed.data.qpos, native.data.qpos)


@pytest.mark.parametrize(("base", "modified", "key", "value"), [
    ("panda_hier_routeB1_obs61d.yaml", "panda_hier_m4_45d_matched.yaml", "obs_mode", "legacy_45d"),
    ("panda_hier_routeB2_joint_res7d.yaml", "panda_hier_routeB2_res015.yaml", "residual_scale", 0.015),
])
def test_config_diffs(base, modified, key, value):
    directory = ROOT / "configs"
    original = load_config(directory / base)
    new = load_config(directory / modified)
    assert new["description"] != original["description"]
    assert new["hierarchy"][key] == value != original["hierarchy"][key]
    original["description"] = new["description"]
    original["hierarchy"][key] = value
    assert new == original


def test_scheduler_dry_run_lists_all_jobs(tmp_path):
    output = tmp_path / "dry"
    args = [str(ROOT / "scripts/python.sh"), "scripts/run_p1_p2_p3.py", "--dry-run", "--output-root", str(output)]
    proc = subprocess.run(args, cwd=ROOT, check=True, capture_output=True, text=True)
    names = """p1_m4_45d_matched_s0 p3_b2_res015_s0 p2_b0_61d_s1 p2_b0_61d_s2
               p2_b1_61d_s1 p2_b1_61d_s2 p2_b2_res040_s1 p2_b2_res040_s2""".split()
    lines = proc.stdout.splitlines()
    assert [line.split()[1] for line in lines[:-1]] == names
    assert all("steps=600000 device=cuda" in line for line in lines[:-1])
    assert lines[-1] == "DRY_RUN_OK jobs=8"
    subset = subprocess.run([*args, "--only", ",".join(reversed(names[:2]))],
                            cwd=ROOT, check=True, capture_output=True, text=True)
    assert [line.split()[1] for line in subset.stdout.splitlines()[:-1]] == names[:2]
    assert not output.exists()


def test_scheduler_recovers_and_skips_completed_job(monkeypatch, tmp_path):
    job = stage5.JOBS[0]
    job_dir = tmp_path / job.name
    interrupted = job_dir / "training"
    interrupted.mkdir(parents=True)
    (interrupted / "partial.log").write_text("interrupted training")
    calls = []

    def train(*args):
        path = Path(args[-1])
        calls.append(("train", path))
        assert path != interrupted
        path.mkdir()
        (path / "result.json").write_text(json.dumps(
            dict(status="completed", actual_timesteps=600_000, seed=job.seed, device="cuda")))
        (path / "manifest.json").write_text(json.dumps(
            dict(original_config_sha256=sha256(job.config_path.read_bytes()).hexdigest())))
        for name in ("sac_panda_best.zip", "sac_panda.zip", "effective_config.yaml"):
            (path / name).write_text("completed artifact")

    def evaluate(current, path, eval_dir, heldout_path, scenes):
        calls.append(("eval", path))
        assert current == job and len(scenes) == 160
        if len(calls) == 2:
            raise RuntimeError("interrupted evaluation")
        return {"dev160": {"best": {}, "final": {}}, "heldout160": {speed: {} for speed in formal.SPEEDS}}

    monkeypatch.setattr(stage5, "_run", train)
    monkeypatch.setattr(stage5, "_evaluate_job", evaluate)
    with pytest.raises(RuntimeError, match="interrupted evaluation"):
        stage5.run_jobs(tmp_path, [job])
    assert json.loads((tmp_path / "job_status.json").read_text())["jobs"][job.name]["status"] == "failed"
    stage5.run_jobs(tmp_path, [job])
    stage5.run_jobs(tmp_path, [job])
    assert [call for call, _ in calls] == ["train", "eval", "eval"]
    assert len({path for _, path in calls}) == 1
    summary = json.loads((tmp_path / "stage5_summary.json").read_text())
    assert summary["completed_count"] == 1
    assert summary["jobs"][job.name]["status"] == "completed"
    assert tuple(summary["jobs"][job.name]["heldout160"]) == formal.SPEEDS
