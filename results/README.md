# Curated Experiment Results & Frozen Benchmarks

This directory archives the verified baseline and hierarchical SAC checkpoints, evaluation reports, and training telemetry without raw intermediate step checkpoints or smoke test artifacts.

## Included Artifacts

- Frozen Stage 1 160-scene benchmark & baseline summary:
  - `../runs/student1/stage1_planner/fixed_scenes_dev160.json`
  - `../runs/student1/stage1_planner/baseline_bench.json`
- `baseline_guide1_600k/`: Frozen 600k Guide-1-aligned SAC baselines (`B0` no-waypoint and `B1` fixed-waypoint, `seed=0`) with `comparison_summary.json`, `sac_panda.zip`, `sac_panda_best.zip`, `result.json`, `manifest.json`, `effective_config.yaml`, and `logs/progress.csv`.
- `stage2_m4_v1/`: Stage 2 initial run (`fast_150k` best + `m4_600k` final + `eval/*.json` + `stage2_summary.json`).
- `stage2_m4_v2_600k/`: Stage 2 v2 run (`sac_panda_best.zip` at 75k + `sac_panda.zip` at 600k + `eval/*.json` + `m4_v2_summary.json` + `logs/progress.csv` + `train.monitor.csv`).
- `stage2_m4_v3_and_m3_600k/`: Stage 2 v3 adaptive curriculum (`M4-v3`) & fixed curriculum (`M3-fixed`) 600k runs (`m4_v3_600k/` + `m3_fixed_600k/` best/final checkpoints, `eval/*.json`, `stage2_v3_summary.json`, `m4_v3_summary.json`, `logs/progress.csv`, `train.monitor.csv`).
- `stage2_ablation_m1_m2_600k/`: Stage 2 ablation runs (`M1` geometric + adaptive, `M2` reachability + adaptive, 600k each) and combined M1–M4 summary (`ablation_m1_m4_summary.json`, `m1_summary.json`, `eval/*.json`, `m1_geometric_600k/`, `m2_reachability_600k/`).
- `stage2_overnight_20261207/`: `B0-adaptive` (no-waypoint + adaptive curriculum, 600k) and M4 stability/performance ablations (`Exp-1` 600k replay, `Exp-2` clean-goal bonus, `Exp-3` Stage 3 25% static training, `Exp-4` 600k replay + 25% static, `Exp-5` 900k extension) with `overnight_summary.json`, `eval/*.json`, logs, and key best/final checkpoints.
- `stage3_exec_ablation/`: Independent held-out 160-scene set (`heldout_scenes_160.json`, `seed=20261207`, `ho_` prefix, 97 known-solvable occluded scenes) and 6-method × static(0×)/dynamic(1×) zero-training paired execution ablation summary (`exec_ablation_heldout160_summary.json`).
- `stage4_route_ab_20261213/`: Route A upper-bound ablations (`routeA1_dense_lr`, `routeA2_terminal_lr`), Route B upgrades (`routeB1_obs61d`, `routeB2_joint_res7d`), strictly matched `b0_adaptive_61d` baseline, and `routeB_diag` (`1×/2×/4×` speed & handoff sweeps) with `stage4_summary.json`, manifests, logs, evals, and best/final checkpoints.
- `stage5_p1_p2_p3_20261214/`: P1 (`M4-45D-matched`), P2 (`B0-61D`, `B1-61D`, `B2-0.04` `seed=1,2`), and P3 (`B2-res015` direct training, `dev160 100.0%/98.9%`, `heldout160 96.9%/93.8%/88.7%/79.4%` across `0×–4×`) plus 11-method formal `seed=0` summary, logs, and best checkpoints.

## 160-Scene Known-Solvable Fixed Benchmark Summary

| Method / Checkpoint | Normal (37) | Wall (39) | U-Shape (37) | Narrow (19) | Known-Solvable Blocked (95) | All 160 |
|---|---:|---:|---:|---:|---:|---:|
| B0 (`no_waypoint_600k`) | 54.1% | 20.5% | 0.0% | 0.0% | 8.4% | 17.5% |
| B1 (`fixed_waypoint_600k`) | 45.9% | 20.5% | 0.0% | 5.3% | 9.5% | 16.3% |
| B3 (`RRT-Connect + servo`) | 97.3% | 100.0% | 100.0% | 94.7% | 98.9% | 81.2% |
| M1 `geometric best` (575k) | 45.9% | 17.9% | 0.0% | 0.0% | 7.4% | 15.0% |
| M1 `geometric final` (600k) | 37.8% | 7.7% | 0.0% | 0.0% | 3.2% | 10.6% |
| M2 `reachability best/final` (600k) | 45.9% | 53.8% | 18.9% | 15.8% | 32.6% | 30.6% |
| M4-v1 `150k best` (100k) | 73.0% | 43.6% | 35.1% | 21.1% | 35.8% | 38.1% |
| M4-v1 `600k final` | 73.0% | 35.9% | 0.0% | 10.5% | 16.8% | 26.9% |
| M4-v2 `600k best` (75k) | 67.6% | 56.4% | 37.8% | 31.6% | 44.2% | 42.5% |
| M4-v2 `600k final` (600k) | 37.8% | 41.0% | 2.7% | 5.3% | 18.9% | 20.0% |
| M3-fixed `600k best` (75k) | 67.6% | 56.4% | 37.8% | 31.6% | 44.2% | 42.5% |
| M3-fixed `600k final` (600k) | 51.4% | 35.9% | 21.6% | 5.3% | 24.2% | 26.3% |
| M4-v3 `600k best` (400k, Stage 3) | 70.3% | 51.3% | 64.9% | 31.6% | 52.6% | 48.1% |
| M4-v3 `600k final` (600k) | 56.8% | 48.7% | 8.1% | 5.3% | 24.2% | 27.5% |
| B0-adaptive `600k best/final` (600k) | 51.4% | 51.3% | 40.5% | 5.3% | 37.9% | 34.4% |
| Exp-1 `buf600k best` (450k) | 70.3% | 71.8% | 48.6% | 26.3% | 53.7% | 48.7% |
| Exp-1 `buf600k final` (600k) | 59.5% | 41.0% | 21.6% | 5.3% | 26.3% | 29.4% |
| Exp-3 `static25 best/final` (350k/600k) | 67.6% / 59.5% | 51.3% / 51.3% | 51.4% / 43.2% | 5.3% / 21.1% | 42.1% / 42.1% | 40.6% / 38.8% |
| Exp-4 `buf600k+static25 best/final` (600k) | 75.7% | 59.0% | 40.5% | 21.1% | 44.2% | 43.8% |
| Exp-5 `900k final` (900k) | 48.6% | 53.8% | 40.5% | 21.1% | 42.1% | 36.2% |

## Module Contribution Breakdown (Known-Solvable Blocked, 95 scenes)

- `M1 -> M2` (C-space full-arm reachability filtering): `+25.2%` (`7.4% -> 32.6%`)
- `M2 -> M4` (Stagnation-triggered online replanning): `+20.0%` (`32.6% -> 52.6%`)
- `M3 -> M4` (Stage-scoped adaptive curriculum vs fixed): `+8.4%` (`44.2% -> 52.6%`)

## Re-evaluating a Curated Checkpoint

```bash
./scripts/python.sh -m research.benchmark.eval_hier \
  --checkpoint results/stage2_m4_v3_and_m3_600k/m4_v3_600k/sac_panda_best.zip \
  --config results/stage2_m4_v3_and_m3_600k/m4_v3_600k/effective_config.yaml \
  --planner-mode reachability_stagnation \
  --scenes runs/student1/stage1_planner/fixed_scenes_dev160.json \
  --output /tmp/reeval_m4_v3_best.json
```
