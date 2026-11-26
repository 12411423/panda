"""Train goal-conditioned Panda SAC and select checkpoints on frozen development scenes."""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4

import yaml

from research.benchmark.eval_fixed import _aggregate
from research.benchmark.eval_hier import evaluate_scenes, validation_subset
from sac_mujoco.config import ROOT, file_sha256, load_config
from sac_mujoco.envs.panda_hier import HIER_CONFIG, LAYOUTS, PLANNER_MODES, PandaHierEnv
from sac_mujoco.training import dump


def stage_metrics(records, stage_cfg):
    active_occluded = stage_cfg["occluded_layouts"]
    active_layouts = ("normal", *active_occluded)
    stage_no_collision_rate = _aggregate([r for r in records if r["layout"] in active_layouts])["no_collision_rate"]
    stage_blocked_success = None
    if active_occluded:
        stage_blocked_success = _aggregate([r for r in records if r["layout"] in active_occluded])["success_rate"]
    return stage_blocked_success, stage_no_collision_rate


class AdaptiveCurriculumController:
    def __init__(self, curriculum):
        self.rules = curriculum["adaptive"]
        self.stages = curriculum["hierarchy_stages"]
        self.num_stages = len(self.stages)
        self.stage = 0
        self.stage_start = 0
        self.unsafe_validations = 0
        self.curriculum_history = []

    def set_stage(self, step, stage, decision):
        if stage != self.stage:
            self.curriculum_history.append(dict(step=step, from_stage=self.stage, to_stage=stage, decision=decision))
            self.stage = stage
            self.stage_start = step
            self.unsafe_validations = 0

    def update(self, step, *, normal_success, blocked_success, no_collision_rate,
               stage_blocked_success=None, stage_no_collision_rate=None):
        rules = self.rules
        use_stage_scope = rules.get("stage_scoped_feedback", True)
        has_occluded = bool(self.stages[self.stage]["occluded_layouts"])
        eff_no_collision = stage_no_collision_rate if use_stage_scope and stage_no_collision_rate is not None else no_collision_rate
        unsafe = eff_no_collision < rules["regress_no_collision"]
        self.unsafe_validations = self.unsafe_validations + 1 if unsafe else 0
        elapsed = step - self.stage_start
        if elapsed >= rules["min_steps_per_stage"]:
            if unsafe and self.stage > 0 and self.unsafe_validations >= rules["regress_patience"]:
                self.set_stage(step, self.stage - 1, "regress")
                return "regress"
            if not unsafe and self.stage + 1 < self.num_stages:
                if normal_success >= rules["advance_normal_success"]:
                    if use_stage_scope:
                        success = blocked_success if stage_blocked_success is None else stage_blocked_success
                        ready = not has_occluded or success >= rules["advance_blocked_success"]
                    else:
                        ready = blocked_success >= rules["advance_blocked_success"]
                    if ready:
                        self.set_stage(step, self.stage + 1, "advance")
                        return "advance"
                max_steps = rules.get("max_steps_per_stage")
                cap_safe = rules.get("advance_cap_no_collision", rules["regress_no_collision"])
                if max_steps is not None and elapsed >= max_steps and eff_no_collision >= cap_safe:
                    self.set_stage(step, self.stage + 1, "advance_cap")
                    return "advance_cap"
        return "hold"


def train(args, cfg, scenes_path, scenes):
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.monitor import Monitor
    from sac_mujoco.algorithms.sac import build_agent
    from sac_mujoco.evaluation import preserve_rng

    budget = cfg["training"]["steps"]
    device = cfg["training"]["device"]
    evaluation = cfg["evaluation"]
    course = cfg["curriculum"]
    controller = AdaptiveCurriculumController(course)
    output = args.output_dir or ROOT / "runs" / (
        datetime.now().strftime("%Y%m%d_%H%M%S") + f"_hier_seed{args.seed}_{uuid4().hex[:6]}")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Run directory must be empty: {output}")
    mode = "functional" if args.smoke_test else "formal"
    dump(output / "manifest.json", dict(algorithm="sac", seed=args.seed, mode=mode, budget=budget, device=device,
                                        original_config_path=str(args.config.resolve()),
                                        original_config_sha256=file_sha256(args.config), effective_config=cfg,
                                        scenes_sha256=file_sha256(scenes_path),
                                        validation_scene_ids=[s["scene_id"] for s in scenes]))
    (output / "effective_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    exposure = {layout: dict(episodes=0, steps=0) for layout in LAYOUTS}
    stage_exposure = {str(i): dict(episodes=0, steps=0) for i in range(len(course["hierarchy_stages"]))}
    episodes = 0
    recent_reward = deque(maxlen=20)
    recent_success = deque(maxlen=20)
    recent_no_collision = deque(maxlen=20)
    history = []
    best = float("-inf")

    env = PandaHierEnv(args.config, config=cfg)
    info_keywords = ("is_success", "no_collision", "accuracy", "num_obstacles", "blocked", "layout",
                     "curriculum_stage", "replan_count", "subgoals_reached")
    with (Monitor(env, str(output / "train.monitor.csv"), info_keywords=info_keywords) as monitored,
          PandaHierEnv(args.config, config=cfg, evaluation=True) as val_env):
        agent = build_agent("sac", monitored, cfg, seed=args.seed, device=device)
        agent.set_logger(configure(str(output / "logs"), ["stdout", "csv"]))

        def validate(step):
            nonlocal best
            with preserve_rng():
                records = evaluate_scenes(agent, val_env, scenes)
            normal = _aggregate([r for r in records if r["layout"] == "normal"])
            overall = _aggregate(records)
            metrics = dict(normal_success=normal["success_rate"], blocked_success=overall["blocked_success"],
                           no_collision_rate=overall["no_collision_rate"])
            score = (evaluation["selection_blocked_weight"] * metrics["blocked_success"]
                     + evaluation["selection_normal_weight"] * metrics["normal_success"])
            stage = controller.stage
            layout_success = {layout: _aggregate([r for r in records if r["layout"] == layout])["success_rate"]
                              for layout in LAYOUTS}
            stage_blocked_success, stage_no_collision_rate = stage_metrics(records, course["hierarchy_stages"][stage])
            decision = "hold"
            if course["mode"] == "adaptive":
                decision = controller.update(step, **metrics, stage_blocked_success=stage_blocked_success,
                                             stage_no_collision_rate=stage_no_collision_rate)
                env.set_stage(controller.stage)
            entry = dict(event="validation", step=step, stage=stage, next_stage=controller.stage, decision=decision,
                         selection_score=score, stage_blocked_success=stage_blocked_success,
                         stage_no_collision_rate=stage_no_collision_rate, layout_success=layout_success, **metrics)
            history.append(entry)
            dump(output / f"validation_{step}.json", dict(**entry, episodes=records))
            if score > best:
                best = score
                agent.save(output / "sac_panda_best.zip")
                dump(output / "best_selection.json", entry)
            print(json.dumps(entry), flush=True)

        class Callback(BaseCallback):
            episode_start = True

            def _on_rollout_start(self):
                step = self.num_timesteps
                if step and step % evaluation["every_steps"] == 0:
                    validate(step)
                if course["mode"] == "fixed":
                    # SB3 resets a finished episode inside the next vectorized step.
                    env.set_curriculum(min(1.0, (step + 1) / budget))
                    controller.set_stage(step + 1, env.stage_idx, "advance")

            def _on_step(self):
                nonlocal episodes
                info = self.locals["infos"][0]
                for counts in (exposure[info["layout"]], stage_exposure[str(info["curriculum_stage"])]):
                    counts["steps"] += 1
                    counts["episodes"] += int(self.episode_start)
                self.episode_start = bool(self.locals["dones"][0])
                if "episode" in info:
                    episodes += 1
                    recent_reward.append(float(info["episode"]["r"]))
                    recent_success.append(float(info["is_success"]))
                    recent_no_collision.append(float(info["no_collision"]))
                    if episodes % 25 == 0:
                        print(json.dumps(dict(event="training_episode", episode=episodes, steps=self.num_timesteps,
                                              stage=info["curriculum_stage"], layout=info["layout"],
                                              reward=recent_reward[-1], mean20=sum(recent_reward) / len(recent_reward),
                                              success20=sum(recent_success) / len(recent_success),
                                              no_collision20=sum(recent_no_collision) / len(recent_no_collision),
                                              replan_count=info["replan_count"])), flush=True)
                return True

        agent.learn(total_timesteps=budget, callback=Callback(), log_interval=1 if args.smoke_test else 25)
        if agent.num_timesteps != budget:
            raise RuntimeError(f"SAC used {agent.num_timesteps} interactions for budget {budget}")
        validate(budget)
        agent.save(output / "sac_panda.zip")
        window = len(recent_reward)
        rollout_summary = dict(episodes=episodes, last_window_episodes=window,
                               mean_reward_last_20=sum(recent_reward) / window if window else None,
                               mean_success_last_20=sum(recent_success) / window if window else None,
                               mean_no_collision_last_20=sum(recent_no_collision) / window if window else None)
        result = dict(status="functional_passed" if args.smoke_test else "completed", mode=mode, algorithm="sac",
                      seed=args.seed, device=device, actual_timesteps=agent.num_timesteps, learning_updates=agent._n_updates,
                      curriculum_history=controller.curriculum_history, layout_exposure=exposure,
                      stage_exposure=stage_exposure, rollout_summary=rollout_summary,
                      validation_history=history, output_dir=str(output.resolve()))
        dump(output / "result.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HIER_CONFIG)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--planner-mode", choices=PLANNER_MODES)
    parser.add_argument("--curriculum-mode", choices=("fixed", "adaptive"))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.steps is not None:
        cfg["training"]["steps"] = args.steps
    if args.device:
        cfg["training"]["device"] = args.device
    if args.planner_mode:
        cfg["hierarchy"]["planner_mode"] = args.planner_mode
    if args.curriculum_mode:
        cfg["curriculum"]["mode"] = args.curriculum_mode
    if args.smoke_test:
        cfg["training"].update(steps=32, device="cpu")
        cfg["task"]["max_episode_steps"] = 8
        cfg["algorithms"]["sac"].update(buffer_size=128, learning_starts=16, batch_size=8)
        cfg["evaluation"].update(every_steps=16, validation_per_layout=1)
    if cfg["curriculum"]["mode"] not in ("fixed", "adaptive") or cfg["hierarchy"]["planner_mode"] not in PLANNER_MODES:
        parser.error("Invalid curriculum or planner mode")
    if args.seed < 0 or min(cfg["training"]["steps"], cfg["evaluation"]["every_steps"]) < 1:
        parser.error("Need a nonnegative seed and positive training and evaluation intervals")
    scenes_path = ROOT / cfg["evaluation"]["validation_scenes_path"]
    scenes = validation_subset(json.loads(scenes_path.read_text())["scenes"], cfg["evaluation"]["validation_per_layout"])
    if args.dry_run:
        print(json.dumps(dict(training_started=False, requested_steps=cfg["training"]["steps"], config=cfg,
                              validation_scene_ids=[s["scene_id"] for s in scenes]), indent=2))
    else:
        print(json.dumps(train(args, cfg, scenes_path, scenes), indent=2))


if __name__ == "__main__":
    main()
