from collections import Counter
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from research.benchmark import scenes
from scripts import run_stage6_final_blind as stage6
from sac_mujoco.config import ROOT

LAYOUTS = ("normal", "wall", "u_shape", "narrow_passage")


def test_per_layout_cli(tmp_path, monkeypatch):
    output = tmp_path / "scenes.json"
    args = ["scenes", "--output", str(output), "--seed", "20261214", "--id-prefix", "small_"]
    for invalid in ("0", "-1", "2.5"):
        monkeypatch.setattr(sys, "argv", [*args, "--per-layout", invalid])
        with pytest.raises(SystemExit) as exc:
            scenes.main()
        assert exc.value.code == 2 and not output.exists()
    monkeypatch.setattr(sys, "argv", [*args, "--per-layout", "2"])
    scenes.main()
    payload = json.loads(output.read_text())
    assert (payload["seed"], payload["id_prefix"], payload["per_layout"]) == (20261214, "small_", 2)
    assert [s["scene_id"] for s in payload["scenes"]] == [
        f"small_{layout}_{i:02d}" for layout in LAYOUTS for i in range(2)
    ]
    dev = scenes.generate_fixed_benchmark(output, per_layout=2)
    archived = json.loads(scenes.OUT_PATH.read_text())
    assert dev["benchmark_name"] == archived["benchmark_name"]
    assert dev["per_layout"] == 2
    for scene in dev["scenes"]:
        reference = next(row for row in archived["scenes"] if row["scene_id"] == scene["scene_id"])
        for key in ("seed", "goal_position", "obstacle_positions"):
            assert scene[key] == reference[key]


def test_locked_scene_set():
    data = stage6.SCENES.read_bytes()
    payload = json.loads(data)
    manifest = json.loads(stage6.SCENES.with_name("test400_manifest.json").read_text())
    assert manifest["scenes_sha256"] == sha256(data).hexdigest()
    assert manifest["scenes_file"] == str(stage6.SCENES.relative_to(ROOT))
    assert datetime.fromisoformat(manifest["created_at"]).utcoffset() == timedelta(0)
    for k, v in dict(total_scenes=400, per_layout=100, seed=202690000, id_prefix="t400_").items():
        assert payload[k] == manifest[k] == v
    rows = payload["scenes"]
    assert len(rows) == 400
    assert {r["scene_id"] for r in rows} == {f"t400_{layout}_{i:02d}" for layout in LAYOUTS for i in range(100)}
    assert Counter(r["layout"] for r in rows) == dict.fromkeys(LAYOUTS, 100)
    assert payload["summary_by_layout"] == manifest["summary_by_layout"]
    for layout in LAYOUTS:
        count = sum(r["solvable"] for r in rows if r["layout"] == layout)
        assert manifest["summary_by_layout"][layout] == dict(count=100, solvable_count=count, solvable_rate=count / 100)
    assert manifest["known_solvable_blocked_count"] == sum(r["solvable"] and r["layout"] != "normal" for r in rows)
    geometry = {(tuple(r["goal_position"]), tuple(map(tuple, r["obstacle_positions"]))) for r in rows}
    scene_seeds = {r["seed"] for r in rows}
    assert len(geometry) == 400 and len(scene_seeds) == 400
    for path in (scenes.OUT_PATH, ROOT / "results/stage3_exec_ablation/heldout_scenes_160.json"):
        other = json.loads(path.read_text())["scenes"]
        assert scene_seeds.isdisjoint(r["seed"] for r in other)
        assert geometry.isdisjoint((tuple(r["goal_position"]), tuple(map(tuple, r["obstacle_positions"]))) for r in other)


def test_dry_run(tmp_path):
    root = tmp_path / "unused"
    proc = subprocess.run(["./scripts/python.sh", "scripts/run_stage6_final_blind.py", "--dry-run",
                           "--output-root", str(root)], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "DRY_RUN_OK training=4 blind=31" in proc.stdout
    for entry in stage6.archived_entries():
        assert entry.entry_id in proc.stdout
        assert entry.config.is_file()
        if entry.checkpoint:
            assert entry.checkpoint.is_file()
    assert not root.exists()


def test_dry_run_rejects_absent_weights_and_bad_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["stage6", "--dry-run", "--only-train-seeds", "1,1"])
    with pytest.raises(SystemExit):
        stage6.main()
    monkeypatch.setattr(sys, "argv", ["stage6", "--dry-run"])
    (tmp_path / "effective_config.yaml").write_bytes(stage6.JOBS[0].config_path.read_bytes())
    monkeypatch.setattr(stage6, "archived_entries", lambda: [stage6.Entry("dummy", 0, "raw", tmp_path)])
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        stage6.main()


@pytest.mark.parametrize(("b", "c", "expected"), [(0, 0, 1.0), (10, 0, 2 / 1024), (5, 5, 1.0), (1, 7, 18 / 256)])
def test_exact_mcnemar(b, c, expected):
    assert stage6.exact_mcnemar(b, c) == stage6.exact_mcnemar(c, b) == expected


def test_stratified_bootstrap():
    layouts = ["wall", "wall", "u_shape", "narrow_passage"]
    assert stage6.stratified_bootstrap_ci([1, 1, 0, -1], layouts) == [25.0, 25.0]
    differences = np.array([-0.5, 0.5, 0, 0.25])
    ci = stage6.stratified_bootstrap_ci(differences, layouts)
    assert ci == stage6.stratified_bootstrap_ci(differences, layouts)
    assert ci[0] < ci[1]
    np.testing.assert_allclose(stage6.stratified_bootstrap_ci(differences + 0.25, layouts), np.array(ci) + 25)


def test_stage6_resume_and_summary(tmp_path, monkeypatch):
    path = tmp_path / "blind.json"
    root = tmp_path / "output"
    rows = [dict(scene_id=f"{layout}_{i}", layout=layout, solvable=True) for layout in LAYOUTS for i in range(2)]
    path.write_text(json.dumps({"scenes": rows}))
    digest = sha256(path.read_bytes()).hexdigest()
    manifest = path.with_name("test400_manifest.json")
    manifest.write_text(json.dumps({"scenes_sha256": digest}))
    args = ["stage6", "--output-root", str(root), "--scenes", str(path)]
    calls = Counter()
    loaded = []
    seeds = {entry.checkpoint: entry.seed for entry in stage6.archived_entries() if entry.checkpoint}

    def run(*command):
        if command[0] == "train_panda_hier.py":
            seed = command[command.index("--seed") + 1]
            config = ROOT / command[command.index("--config") + 1]
            assert command[command.index("--device") + 1] == "cuda"
            assert command[command.index("--steps") + 1] == 600_000
            destination = command[-1]
            destination.mkdir(parents=True)
            (destination / "effective_config.yaml").write_bytes(config.read_bytes())
            (destination / "result.json").write_text(json.dumps(
                dict(status="completed", actual_timesteps=600000, seed=seed, device="cuda")))
            (destination / "manifest.json").write_text(json.dumps(
                dict(original_config_sha256=sha256(config.read_bytes()).hexdigest())))
            for name in ("sac_panda_best.zip", "sac_panda.zip"):
                (destination / name).write_text(f"mock seed {seed}")
            seeds[destination / "sac_panda_best.zip"] = seed
            calls["train"] += 1
        else:
            assert command[:2] == ("-m", "research.benchmark.eval_hier")
            assert command[command.index("--scenes") + 1] == stage6.DEV_SCENES
            output = command[-1]
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps({"summary": {"all_160": {"count": 160}}}))
            calls["dev"] += 1

    def evaluate(checkpoint, config_path, scenes, speeds, mode, *, actor):
        assert actor == checkpoint and config_path.is_file()
        if calls["blind"] == 3 and not calls["interrupted"]:
            calls["interrupted"] += 1
            raise RuntimeError("simulated interruption")
        calls["blind"] += 1
        n_success = seeds[checkpoint] + 1 if mode.startswith("b2_res015") else int(mode == "H8")
        episodes = [dict(scene_id=r["scene_id"], success=2 <= i < 2 + n_success) for i, r in enumerate(scenes)]
        if mode == "H8":
            episodes.reverse()
        metrics = {k: 1.0 for k in stage6.KSB_FIELDS if k not in stage6.ALIASES}
        metrics.update(success_rate=n_success / 6, deadline_20ms_miss_rate=0.05, residual_proj_ratio_mean=-0.25,
                       residual_full_cancel_rate=0.125, count=6)
        summary = {stage6.KSB: metrics, "all_160": dict(metrics, count=8)}
        for layout in LAYOUTS:
            summary[layout] = summary[layout + "_solvable"] = dict(metrics, count=2)
        return {speed: dict(episodes=episodes, summary=summary) for speed in speeds}

    def load(checkpoint):
        loaded.append(checkpoint)
        return checkpoint

    monkeypatch.setattr(stage6, "_run", run)
    monkeypatch.setattr(stage6, "load_actor", load)
    monkeypatch.setattr(stage6, "evaluate_custom_checkpoint", evaluate)
    monkeypatch.setattr(sys, "argv", [*args, "--only-train-seeds", "2,1", "--skip-blind"])
    stage6.main()
    assert calls == {"train": 2, "dev": 4}
    assert not (root / "blind_eval").exists()
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        stage6.main()
    assert len(list((root / "blind_eval").glob("*.json"))) == 3
    assert not (root / "stage6_test400_summary.json").exists()
    stage6.main()
    assert calls == {"train": 4, "dev": 8, "blind": 31, "interrupted": 1}
    assert len(list((root / "blind_eval").glob("*.json"))) == 31
    assert len(set(loaded)) == 12
    assert len(loaded) == 13  # One checkpoint was loaded again after interruption.
    status = json.loads((root / "stage6_train_status.json").read_text())
    assert all(j["status"] == "completed" for j in status["jobs"].values())
    summary = json.loads((root / "stage6_test400_summary.json").read_text())
    assert summary["scenes_sha256"] == digest
    assert summary["total_scenes"] == 8 and summary["known_solvable_blocked_count"] == 6
    for speed in stage6.SPEEDS:
        families = summary["families"][speed]
        assert len(families) == 11
        family = families["B2_res015"]
        assert family["seeds"] == list(range(5)) and family["n_seeds"] == 5
        assert family["metrics"]["all_scenes"]["count"]["mean"] == 8
        ksb = family["metrics"][stage6.KSB]
        assert ksb["success_rate"]["std"] == pytest.approx(np.std(np.arange(1, 6) / 6, ddof=1))
        assert ksb["success_rate"]["mean"] == 0.5
        assert ksb["step_over_20ms_rate"]["mean"] == 0.05
        assert ksb["residual_projection_ratio_mean"]["mean"] == -0.25
        assert families["B3_online"]["metrics"][stage6.KSB]["success_rate"]["std"] == 0
        pairs = summary["paired_comparisons"][speed]
        assert len(pairs) == 8
        pair = pairs["B2_res015_vs_B3_online"]
        assert pair["mean_diff_pp"] == pytest.approx(50)
        assert pair["all_seeds_beat_baseline"] is True
        assert pair["majority_vote_mcnemar"]["a_only_wins"] == 3
        assert [r["a_only_wins"] for r in pair["per_seed_mcnemar"]] == [1, 2, 3, 4, 5]
        matched = pairs["B2_res015_vs_B1_61D_H8"]
        assert [r["seed"] for r in matched["per_seed_mcnemar"]] == [0, 1, 2]
        assert [r["a_only_wins"] for r in matched["per_seed_mcnemar"]] == [0, 1, 2]
        assert matched["all_seeds_beat_baseline"] is False
        assert matched["majority_vote_mcnemar"]["a_only_wins"] == 2

    monkeypatch.setattr(sys, "argv", [*args, "--skip-train"])
    stage6.main()
    assert calls["blind"] == 31 and len(loaded) == 13
    manifest.write_text(json.dumps({"scenes_sha256": "tampered"}))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        stage6.main()
    manifest.write_text(json.dumps({"scenes_sha256": digest}))
    (root / "b2_res015_s4/training/sac_panda_best.zip").write_text("changed weights")
    with pytest.raises(ValueError, match="cache input mismatch"):
        stage6.main()
    assert calls["blind"] == 31
