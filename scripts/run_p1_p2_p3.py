"""Run Stage 5 training jobs sequentially and evaluate each completed checkpoint."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from sac_mujoco.config import ROOT, load_config

if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from research.benchmark.eval_fixed import SCENES_PATH as DEV_SCENES
from research.benchmark.eval_route_b_formal import (
    SPEEDS, default_heldout_path, evaluate_custom_checkpoint, load_actor, make_report,
)

OUTPUT_ROOT = ROOT / "runs/student1/stage5_p1_p2_p3"
BUDGET = 600_000
PYTHON = ROOT / "scripts/python.sh"


@dataclass(frozen=True)
class Job:
    name: str
    config: str
    seed: int
    modes: tuple[str, ...]

    @property
    def config_path(self):
        return ROOT / "configs" / self.config


B2_MODES = ("b2_res000", "b2_res015", "b2_res015_shield")
JOBS = (
    Job("p1_m4_45d_matched_s0", "panda_hier_m4_45d_matched.yaml", 0, ("raw",)),
    Job("p3_b2_res015_s0", "panda_hier_routeB2_res015.yaml", 0, B2_MODES),
    *(Job(f"p2_b0_61d_s{seed}", "panda_b0_adaptive_61d.yaml", seed, ("raw", "H8"))
      for seed in (1, 2)),
    *(Job(f"p2_b1_61d_s{seed}", "panda_hier_routeB1_obs61d.yaml", seed, ("raw", "shield", "H8", "H8_cap04"))
      for seed in (1, 2)),
    *(Job(f"p2_b2_res040_s{seed}", "panda_hier_routeB2_joint_res7d.yaml", seed, (*B2_MODES, "b2_res040"))
      for seed in (1, 2)),
)


def _read(path):
    return json.loads(path.read_text())


def _atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
        try:
            json.dump(payload, temp, indent=2, allow_nan=False)
            temp.write("\n")
            temp.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def _run(*args):
    subprocess.run([str(PYTHON), *map(str, args)], cwd=ROOT, check=True)


def _training_complete(path, job):
    required = ("result.json", "manifest.json", "effective_config.yaml", "sac_panda_best.zip", "sac_panda.zip")
    if not all((path / name).is_file() and (path / name).stat().st_size for name in required):
        return False
    try:
        result = _read(path / "result.json")
        manifest = _read(path / "manifest.json")
    except json.JSONDecodeError:
        return False
    return (result.get("status") == "completed" and result.get("actual_timesteps") == BUDGET
            and result.get("seed") == job.seed and result.get("device") == "cuda"
            and manifest.get("original_config_sha256") == sha256(job.config_path.read_bytes()).hexdigest())


def _training_directory(job_dir, job, previous):
    if previous.get("training_dir"):
        path = Path(previous["training_dir"])
        if _training_complete(path, job):
            return path
    path = job_dir / "training"
    attempt = 1
    while path.exists() and any(path.iterdir()):
        if _training_complete(path, job):
            return path
        attempt += 1
        path = job_dir / f"training_retry_{attempt}"
    return path


def _compact(summary):
    return {group: {field: summary[group][field] for field in ("count", "success_rate", "no_collision_rate")}
            for group in ("all_160", "known_solvable_blocked")}


def _evaluate_job(job, training_dir, eval_dir, heldout_path, scenes):
    config = training_dir / "effective_config.yaml"
    best = training_dir / "sac_panda_best.zip"
    final = training_dir / "sac_panda.zip"
    dev160 = {}
    for name, checkpoint in (("best", best), ("final", final)):
        output = eval_dir / f"dev160_{name}.json"
        _run("-m", "research.benchmark.eval_hier", "--checkpoint", checkpoint, "--config", config,
             "--scenes", DEV_SCENES, "--output", output)
        dev160[name] = _compact(_read(output)["summary"])

    actor = load_actor(best)
    results = {speed: {} for speed in SPEEDS}
    for mode in job.modes:
        evaluated = evaluate_custom_checkpoint(best, config, scenes, SPEEDS, mode, actor=actor)
        for speed, record in evaluated.items():
            results[speed][mode] = record
    _atomic_json(eval_dir / "heldout160_best_formal.json", make_report(heldout_path, results))
    return dict(dev160=dev160, heldout160={
        speed: {mode: _compact(record["summary"]) for mode, record in methods.items()}
        for speed, methods in results.items()
    }, heldout_checkpoint="best")


def _save_status(root, status):
    _atomic_json(root / "job_status.json", status)
    completed = {job.name: status["jobs"][job.name] for job in JOBS
                 if status["jobs"].get(job.name, {}).get("status") == "completed"}
    _atomic_json(root / "stage5_summary.json", dict(completed_count=len(completed), jobs=completed))


def run_jobs(output_root, jobs):
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / ".scheduler.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A Stage 5 scheduler is already using {output_root}") from exc
        _run_locked(output_root, jobs)


def _run_locked(root, jobs):
    status_path = root / "job_status.json"
    status = _read(status_path) if status_path.exists() else {"jobs": {}}
    _save_status(root, status)
    heldout_path = default_heldout_path()
    scenes = _read(heldout_path)["scenes"]
    for job in jobs:
        previous = status["jobs"].get(job.name, {})
        if previous.get("status") == "completed":
            print(f"SKIP {job.name} (completed)", flush=True)
            continue
        job_dir = root / job.name
        training_dir = _training_directory(job_dir, job, previous)
        entry = dict(status="running", seed=job.seed, config=str(job.config_path), timesteps=BUDGET,
                     training_dir=str(training_dir), eval_dir=str(job_dir / "eval"), modes=list(job.modes))
        status["jobs"][job.name] = entry
        _save_status(root, status)
        print(f"START {job.name}", flush=True)
        try:
            if not _training_complete(training_dir, job):
                _run("train_panda_hier.py", "--config", job.config_path, "--seed", job.seed,
                     "--device", "cuda", "--steps", BUDGET, "--output-dir", training_dir)
            if not _training_complete(training_dir, job):
                raise RuntimeError(f"Training artifacts are incomplete in {training_dir}")
            metrics = _evaluate_job(job, training_dir, job_dir / "eval", heldout_path, scenes)
        except (Exception, KeyboardInterrupt) as exc:
            entry.update(status="failed", error=str(exc) or type(exc).__name__)
            _save_status(root, status)
            raise
        entry.update(status="completed", completed_at=datetime.now(timezone.utc).isoformat(), **metrics)
        _save_status(root, status)
        print(f"DONE {job.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--only", help="Comma-separated job names")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jobs = JOBS
    if args.only is not None:
        selected = [name.strip() for name in args.only.split(",")]
        unknown = set(selected) - {job.name for job in JOBS}
        if unknown or len(set(selected)) != len(selected):
            parser.error("--only requires unique known job names")
        jobs = tuple(job for job in JOBS if job.name in selected)
    if args.dry_run:
        for index, job in enumerate(jobs, 1):
            load_config(job.config_path)
            print(f"{index}. {job.name} config=configs/{job.config} seed={job.seed} "
                  f"steps={BUDGET} device=cuda dev160=best,final "
                  f"heldout160=best speeds={','.join(SPEEDS)} modes={','.join(job.modes)}")
        print(f"DRY_RUN_OK jobs={len(jobs)}")
        return
    run_jobs(args.output_root.resolve(), jobs)


if __name__ == "__main__":
    main()
