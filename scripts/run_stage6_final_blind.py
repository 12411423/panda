"""Train four B2 replicas and evaluate the fixed 31-entry Stage 6 blind matrix."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path
import sys

import numpy as np

from sac_mujoco.config import ROOT, load_config

if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from research.benchmark.eval_route_b_formal import (
    METHODS, ROUTE_B_ARCHIVE, SPEEDS, evaluate_custom_checkpoint, load_actor, make_report,
)
from scripts.run_p1_p2_p3 import (
    BUDGET, DEV_SCENES, Job, _atomic_json, _read, _run, _training_complete, _training_directory,
)

OUTPUT_ROOT = ROOT / "runs/student1/stage6_final_blind"
SCENES = ROOT / "results/stage6_final_blind/test400_blind.json"
STAGE5 = ROOT / "results/stage5_p1_p2_p3_20261214"
TRAIN_CONFIG = "panda_hier_routeB2_res015.yaml"
JOBS = tuple(Job(f"b2_res015_s{s}", TRAIN_CONFIG, s, ()) for s in range(1, 5))
BLOCKED = ("wall", "u_shape", "narrow_passage")
KSB = "known_solvable_blocked"
KSB_FIELDS = (
    "success_rate", "reach_rate", "no_collision_rate", "post_reach_collision_count",
    "replan_count_mean", "step_latency_ms_p50", "step_latency_ms_p95", "step_latency_ms_p99",
    "step_latency_ms_max", "episodes_with_20ms_miss_rate", "step_over_20ms_rate",
)
ALIASES = {"step_over_20ms_rate": "deadline_20ms_miss_rate",
           "residual_projection_ratio_mean": "residual_proj_ratio_mean"}
BASELINES = ("B3_online", "B2_res000", "B0_61D_H8", "B1_61D_H8")
B2_FAMILIES = ("B2_res015", "B2_res015_shield")


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _load_scenes(path, manifest):
    data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if manifest.exists() or path.resolve() == SCENES.resolve():
        if _read(manifest)["scenes_sha256"] != digest:
            raise ValueError(f"Scene SHA-256 mismatch for {path}")
    scenes = json.loads(data)["scenes"]
    if len({s["scene_id"] for s in scenes}) != len(scenes) or not scenes:
        raise ValueError("Expected unique scene IDs and a nonempty scene set")
    return scenes, digest


@dataclass(frozen=True)
class Entry:
    family: str
    seed: int | None
    mode: str
    directory: Path

    @property
    def entry_id(self):
        return self.family if self.seed is None else f"{self.family}_s{self.seed}"

    @property
    def config(self):
        return self.directory / "effective_config.yaml"

    @property
    def checkpoint(self):
        return None if self.seed is None else self.directory / "sac_panda_best.zip"


def archived_entries():
    b3 = ROOT / "results/stage3_exec_ablation/exp4_buf600k_static25"
    if not (b3 / "effective_config.yaml").is_file():
        b3 = METHODS["B3_online"][0]
    yield Entry("B3_online", None, "B3", b3)
    yield Entry("B2_res000", None, "b2_res000", STAGE5 / "p3_b2_res015_s0")
    yield Entry("M4_45D_matched_raw", 0, "raw", STAGE5 / "p1_m4_45d_matched_s0")
    for name, archive, modes in (
        ("b0", "b0_adaptive_61d", ("raw", "H8")),
        ("b1", "routeB1_obs61d", ("raw", "shield", "H8", "H8_cap04")),
    ):
        for seed in range(3):
            directory = STAGE5 / f"p2_{name}_61d_s{seed}" if seed else ROUTE_B_ARCHIVE / archive
            for mode in modes:
                yield Entry(f"{name.upper()}_61D_{mode}", seed, mode, directory)
    for family in B2_FAMILIES:
        yield Entry(family, 0, family.lower(), STAGE5 / "p3_b2_res015_s0")


def _entries(root, status, *, dry_run=False):
    entries = list(archived_entries())
    for job in JOBS:
        previous = status["jobs"].get(job.name, {})
        directory = _training_directory(root / job.name, job, previous)
        if not dry_run and not _training_complete(directory, job):
            raise FileNotFoundError(f"Phase 6B requires completed training for {job.name} in {directory}")
        entries.extend(Entry(family, job.seed, family.lower(), directory) for family in B2_FAMILIES)
    return entries


def _preflight(entries):
    for path in {entry.config for entry in entries}:
        load_config(path)
    for path in {entry.checkpoint for entry in entries if entry.checkpoint}:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty checkpoint: {path}")


def _train(root, jobs, status):
    status_path = root / "stage6_train_status.json"
    for job in jobs:
        directory = root / job.name
        previous = status["jobs"].get(job.name, {})
        training = _training_directory(directory, job, previous)
        pending = []
        for name, filename in (("best", "sac_panda_best.zip"), ("final", "sac_panda.zip")):
            checkpoint = training / filename
            output = directory / "eval" / f"dev160_{name}.json"
            cached = previous.get("dev160", {}).get(name, {})
            if not (output.is_file() and checkpoint.is_file() and cached.get("sha256") == _digest(checkpoint)):
                pending.append((name, checkpoint, output))
        if not pending and previous.get("status") == "completed":
            continue
        state = dict(status="running", seed=job.seed, training_dir=str(training),
                     dev160=previous.get("dev160", {}).copy())
        status["jobs"][job.name] = state
        _atomic_json(status_path, status)
        try:
            if not _training_complete(training, job):
                _run("train_panda_hier.py", "--config", job.config_path.relative_to(ROOT),
                     "--seed", job.seed, "--device", "cuda", "--steps", BUDGET, "--output-dir", training)
            if not _training_complete(training, job):
                raise RuntimeError(f"Incomplete training in {training}")
            for name, checkpoint, output in pending:
                _run("-m", "research.benchmark.eval_hier", "--config", training / "effective_config.yaml",
                     "--scenes", DEV_SCENES, "--checkpoint", checkpoint, "--output", output)
                state["dev160"][name] = dict(sha256=_digest(checkpoint), summary=_read(output)["summary"])
                _atomic_json(status_path, status)
        except (Exception, KeyboardInterrupt) as exc:
            state.update(status="failed", error=str(exc) or type(exc).__name__)
            _atomic_json(status_path, status)
            raise
        state.update(status="completed", completed_at=datetime.now(timezone.utc).isoformat())
        _atomic_json(status_path, status)


def exact_mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / (1 << n))


def stratified_bootstrap_ci(differences, layouts):
    differences = np.asarray(differences, dtype=float)
    layouts = np.asarray(layouts)
    rng = np.random.default_rng(20261214)
    totals = np.zeros(10_000)
    for layout in BLOCKED:
        group = differences[layouts == layout]
        if len(group):
            totals += rng.choice(group, size=(len(totals), len(group)), replace=True).sum(axis=1)
    return np.percentile(totals * (100 / len(differences)), [2.5, 97.5]).tolist()


def _mcnemar(a, b):
    a_only = int(np.count_nonzero(a & ~b))
    b_only = int(np.count_nonzero(b & ~a))
    return dict(n_scenes=len(a), a_success_rate=float(a.mean()), b_success_rate=float(b.mean()),
                diff_pp=100 * (a_only - b_only) / len(a), a_only_wins=a_only, b_only_wins=b_only,
                exact_p_value=exact_mcnemar(a_only, b_only))


def _compare(a, b, layouts):
    paired = []
    for seed, outcomes in a.items():
        if seed in b or None in b:
            paired.append(dict(seed=seed, **_mcnemar(outcomes, b[None] if None in b else b[seed])))
    a_mean = np.mean(list(a.values()), axis=0)
    b_mean = np.mean(list(b.values()), axis=0)
    differences = a_mean - b_mean
    return dict(mean_diff_pp=float(differences.mean() * 100),
                bootstrap_95ci_pp=stratified_bootstrap_ci(differences, layouts),
                per_seed_mcnemar=paired, majority_vote_mcnemar=_mcnemar(a_mean > 0.5, b_mean > 0.5),
                all_seeds_beat_baseline=all(pair["a_only_wins"] > pair["b_only_wins"] for pair in paired))


def _distribution(per_seed):
    values = [v for v in per_seed.values() if v is not None]
    return dict(mean=float(np.mean(values)) if values else None,
                std=float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                min=min(values, default=None), max=max(values, default=None), per_seed=per_seed)


def _family_metrics(family, summaries):
    metrics = {}
    for group in (KSB, "all_scenes", "normal", *BLOCKED, *(f"{layout}_solvable" for layout in BLOCKED)):
        source = "all_160" if group == "all_scenes" else group
        fields = KSB_FIELDS if group == KSB else ("count", "success_rate", "no_collision_rate")
        if group == KSB and family.startswith("B2_"):
            fields += ("residual_full_cancel_rate", "residual_projection_ratio_mean")
        metrics[group] = {}
        for field in fields:
            per_seed = {str(seed) if seed is not None else "deterministic": summary[source][ALIASES.get(field, field)]
                        for seed, summary in summaries.items()}
            metrics[group][field] = _distribution(per_seed)
    return dict(n_seeds=len(summaries), seeds=list(summaries), metrics=metrics)


def _blind(root, entries, scenes_path, scenes, digest):
    _preflight(entries)
    blocked = [s for s in scenes if s["layout"] != "normal" and s["solvable"]]
    if not blocked:
        raise ValueError("Blind evaluation requires known-solvable blocked scenes")
    layouts = [s["layout"] for s in blocked]
    ids = {s["scene_id"] for s in scenes}
    summaries = {speed: defaultdict(dict) for speed in SPEEDS}
    outcomes = {speed: defaultdict(dict) for speed in SPEEDS}
    loaded_path = actor = None
    for entry in entries:
        cache = root / "blind_eval" / f"{entry.entry_id}.json"
        metadata = dict(entry_id=entry.entry_id, family=entry.family, seed=entry.seed, mode=entry.mode,
                        scenes_sha256=digest, config_sha256=_digest(entry.config),
                        checkpoint_sha256=_digest(entry.checkpoint) if entry.checkpoint else None)
        if cache.exists():
            report = _read(cache)
            if any(report[k] != v for k, v in metadata.items()):
                raise ValueError(f"Blind cache input mismatch: {cache}")
        else:
            if entry.checkpoint != loaded_path:
                loaded_path = entry.checkpoint
                actor = load_actor(loaded_path) if loaded_path else None
            print(f"6B {entry.entry_id}", flush=True)
            records = evaluate_custom_checkpoint(entry.checkpoint, entry.config, scenes, SPEEDS, entry.mode, actor=actor)
            report = make_report(scenes_path, {speed: {entry.entry_id: records[speed]} for speed in SPEEDS})
            if report["scenes_sha256"] != digest:
                raise ValueError("Scenes changed during blind evaluation")
            report.update(metadata)
        for speed in SPEEDS:
            result = report["results"][speed][entry.entry_id]
            rows = result["episodes"]
            success = {row["scene_id"]: row["success"] for row in rows}
            if len(rows) != len(ids) or success.keys() != ids:
                raise ValueError(f"Scene IDs differ in {entry.entry_id} at {speed}")
            summaries[speed][entry.family][entry.seed] = result["summary"]
            outcomes[speed][entry.family][entry.seed] = np.array([success[s["scene_id"]] for s in blocked], dtype=bool)
        if not cache.exists():
            _atomic_json(cache, report)

    families = {}
    comparisons = {}
    for speed in SPEEDS:
        families[speed] = {name: _family_metrics(name, values) for name, values in summaries[speed].items()}
        comparisons[speed] = {f"{a}_vs_{b}": _compare(outcomes[speed][a], outcomes[speed][b], layouts)
                              for a in B2_FAMILIES for b in BASELINES}
    _atomic_json(root / "stage6_test400_summary.json", dict(
        scenes_file=str(scenes_path), scenes_sha256=digest, total_scenes=len(scenes),
        known_solvable_blocked_count=len(blocked), speeds=SPEEDS, generated_at=datetime.now(timezone.utc).isoformat(),
        families=families, paired_comparisons=comparisons,
    ))


def _plan(root, jobs, entries):
    print(f"6A cuda steps={BUDGET} dev160=best,final configs/{TRAIN_CONFIG}")
    print("  " + ", ".join(job.name for job in jobs) if jobs else "  skipped")
    print(f"6B serial speeds={','.join(SPEEDS)} entries={len(entries)}")
    for _, group in groupby(entries, key=lambda e: e.checkpoint):
        print("  " + " ".join(f"{e.entry_id}={e.mode}" for e in group))
    print(f"output_root={root}")
    print(f"DRY_RUN_OK training={len(jobs)} blind={len(entries)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--scenes", type=Path, default=SCENES)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--only-train-seeds", default="1,2,3,4")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-blind", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    seeds = [s.strip() for s in args.only_train_seeds.split(",")]
    if len(set(seeds)) != len(seeds) or not set(seeds) <= {"1", "2", "3", "4"}:
        parser.error("--only-train-seeds requires a unique subset of 1,2,3,4")
    jobs = [job for job in JOBS if not args.skip_train and str(job.seed) in seeds]
    root = args.output_root.resolve()
    status_path = root / "stage6_train_status.json"
    if args.dry_run or jobs:
        load_config(ROOT / "configs" / TRAIN_CONFIG)
    if args.dry_run or not args.skip_blind:
        manifest = args.manifest or args.scenes.with_name("test400_manifest.json")
        if args.manifest and not manifest.is_file():
            parser.error(f"Missing manifest: {manifest}")
        scenes, digest = _load_scenes(args.scenes, manifest)
        archived = list(archived_entries())
        _preflight(archived)
        if args.dry_run:
            status = _read(status_path) if status_path.exists() else {"jobs": {}}
            print(f"Archived inputs verified: {len(archived)} entries, B3={archived[0].config.relative_to(ROOT)}")
            print(f"scenes={len(scenes)} SHA-256={digest}")
            _plan(root, jobs, [] if args.skip_blind else _entries(root, status, dry_run=True))
            return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = _read(status_path) if status_path.exists() else {"jobs": {}}
        _train(root, jobs, status)
        if not args.skip_blind:
            if _digest(args.scenes) != digest or (manifest.exists() and _read(manifest)["scenes_sha256"] != digest):
                raise ValueError("Scenes changed during training")
            _blind(root, _entries(root, status), args.scenes, scenes, digest)


if __name__ == "__main__":
    main()
