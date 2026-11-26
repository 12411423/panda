"""Manual single-run training and strictly separated bounded functional checks."""
from collections import Counter,deque
from copy import deepcopy
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import uuid

import yaml

from .config import ROOT, file_sha256


def dump(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n");tmp.replace(path)


def source_hashes():
    files={}
    for base,dirs,names in os.walk(ROOT):
        dirs[:]=[d for d in dirs if d not in {".venv",".python",".cache","runs",".git","__pycache__"}]
        for name in names:
            p=Path(base)/name
            if p.suffix.lower() in {".py",".xml",".yaml",".yml",".toml",".lock",".obj",".stl"}:
                files[str(p.relative_to(ROOT))]=file_sha256(p)
    return files


def train(config_path, config, *, algorithm, steps, seed, output_dir=None,device="cuda",functional=False):
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.logger import configure
    from .algorithms.sac import build_agent
    from .envs.panda_paper_like import PandaPaperLikeEnv
    from .evaluation import evaluate_agent,preserve_rng

    cfg=deepcopy(config)
    if functional:
        steps=32;device="cpu"
        cfg["task"]["max_episode_steps"]=8
        cfg["algorithms"]["sac"].update(buffer_size=128,learning_starts=16,batch_size=8)
        cfg["algorithms"]["ppo"].update(n_steps=16,batch_size=8,n_epochs=2)
        cfg["evaluation"].update(every_steps=16,episodes_per_k=1,validation_episodes_per_k=1)
    if type(steps) is not int or steps<1 or seed<0:
        raise ValueError("Positive integer step budget and nonnegative seed required")
    if algorithm=="ppo" and (steps%cfg["algorithms"]["ppo"]["n_steps"] or cfg["evaluation"]["every_steps"]%cfg["algorithms"]["ppo"]["n_steps"]):
        raise ValueError("PPO budget and evaluation interval must align with n_steps; refusing silent overshoot")
    if algorithm=="sac" and steps<=cfg["algorithms"]["sac"]["learning_starts"]:
        raise ValueError("Budget must exceed SAC warmup for an actual learning check")
    cfg["training"]["steps"]=steps
    cfg["training"]["device"]=device
    output=Path(output_dir) if output_dir else ROOT/"runs"/(datetime.now().strftime("%Y%m%d_%H%M%S")+f"_{algorithm}_seed{seed}_"+uuid.uuid4().hex[:6])
    output.mkdir(parents=True,exist_ok=False)
    env=None;agent=None;started=time.perf_counter();evaluation_seconds=0.0;best=-1.0
    optimizer_counts={}
    mode="functional" if functional else "formal"
    try:
        env=PandaPaperLikeEnv(config_path,config=cfg)
        versions={n:importlib.metadata.version(n) for n in ["torch","mujoco","gymnasium","stable-baselines3","numpy"]}
        sources=source_hashes()
        protocol=dict(effective_config=cfg,steps=steps,mode=mode,versions=versions,sources=sources,device=device)
        fingerprint=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
        manifest=dict(algorithm=algorithm,seed=seed,implementation="SB3 guide reconstruction",mode=mode,
                      original_config_path=str(Path(config_path).resolve()),original_config_sha256=file_sha256(config_path),
                      effective_config=cfg,budget=steps,versions=versions,source_sha256=sources,
                      fingerprint=fingerprint,device=device,environment=env.comparison_metadata())
        dump(output/"manifest.json",manifest)
        (output/"effective_config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
        monitored=Monitor(env,str(output/"train.monitor.csv"),info_keywords=("is_success","safe_rate","accuracy","num_obstacles","blocked","curriculum_stage","curriculum_max_obstacles"))
        agent=build_agent(algorithm,monitored,cfg,seed=seed,device=device)
        optimizers=({"actor":agent.actor.optimizer,"critic":agent.critic.optimizer,
                     "entropy":agent.ent_coef_optimizer} if algorithm=="sac" else {"policy":agent.policy.optimizer})
        for name,optimizer in optimizers.items():
            if optimizer is None:
                continue
            optimizer_counts[name]=0
            original_step=optimizer.step
            def counted_step(*args,_step=original_step,_name=name,**kwargs):
                value=_step(*args,**kwargs)
                optimizer_counts[_name]+=1
                return value
            optimizer.step=counted_step
        agent.set_logger(configure(str(output/"logs"),["stdout","csv"]))
        episodes=0;recent=deque(maxlen=20);recent_safe=deque(maxlen=20);recent_accuracy=deque(maxlen=20)
        evaluations=[];best_mean20=float("-inf")
        exposure=Counter()

        def evaluate_checkpoint():
            nonlocal evaluation_seconds,best
            before=time.perf_counter();step=int(agent.num_timesteps)
            name=f"{algorithm}_step_{step}.zip";agent.save(output/name)
            with preserve_rng():
                result=evaluate_agent(agent,config_path,config=cfg,episodes=cfg["evaluation"]["validation_episodes_per_k"],seed_start=cfg["evaluation"]["seed_start"])
            evaluation_seconds+=time.perf_counter()-before
            result.update(actual_timesteps=step,checkpoint=name,training_seconds=time.perf_counter()-started-evaluation_seconds)
            dump(output/f"evaluation_{step}.json",result);evaluations.append(result)
            if result["macro_success"]>best:
                best=result["macro_success"];agent.save(output/f"{algorithm}_panda_best.zip")
                dump(output/"best_selection.json",dict(criterion="fixed far-regime macro episode success over k=1..5",actual_timesteps=step,score=best))
            print(json.dumps(dict(event="fixed_evaluation",algorithm=algorithm,seed=seed,steps=step,macro_success=result["macro_success"])),flush=True)

        class Callback(BaseCallback):
            def _on_step(self):
                nonlocal episodes,best_mean20
                # VecEnv resets a completed episode before _on_step. Set the
                # next step's progress now so exact staged boundaries are not
                # delayed by an entire episode. Legacy profile stays unchanged.
                next_step=self.num_timesteps+int(bool(cfg['curriculum'].get('stages')))
                env.set_curriculum(min(1.0,next_step/steps))
                for info in self.locals.get("infos",[]):
                    if "episode" in info:
                        episodes+=1;recent.append(float(info["episode"]["r"]))
                        recent_safe.append(info["safe_rate"]);recent_accuracy.append(info["accuracy"])
                        exposure[(info['curriculum_stage'],info['num_obstacles'],bool(info['blocked']))]+=1
                        best_mean20=max(best_mean20,sum(recent)/len(recent))
                        if episodes%25==0:
                            print(json.dumps(dict(event="training_episode",episode=episodes,steps=self.num_timesteps,
                                                  reward=recent[-1],mean20=sum(recent)/len(recent),safe=info["safe_rate"],accuracy=info["accuracy"])),flush=True)
                return True

            def _on_rollout_start(self):
                if self.model.num_timesteps and self.model.num_timesteps%cfg["evaluation"]["every_steps"]==0:
                    evaluate_checkpoint()

        agent.learn(total_timesteps=steps,callback=Callback())
        if agent.num_timesteps!=steps:
            raise RuntimeError("Actual interaction count differs from requested budget")
        evaluate_checkpoint();agent.save(output/f"{algorithm}_panda.zip")
        before=time.perf_counter()
        with preserve_rng():
            held_out=evaluate_agent(agent,config_path,config=cfg,episodes=cfg["evaluation"]["episodes_per_k"],seed_start=cfg["evaluation"]["test_seed_start"])
        evaluation_seconds+=time.perf_counter()-before
        held_out.update(actual_timesteps=int(agent.num_timesteps),checkpoint=f"{algorithm}_panda.zip",split="held_out_final_budget")
        dump(output/"test_final.json",held_out)
        if source_hashes()!=sources:
            raise RuntimeError("Source or task assets changed during execution")
        result=dict(status="functional_passed" if functional else "completed",mode=mode,algorithm=algorithm,seed=seed,
                    actual_timesteps=int(agent.num_timesteps),optimizer_updates=sum(optimizer_counts.values()),
                    optimizer_steps_by_component=optimizer_counts,learning_updates=int(agent._n_updates),
                    learning_update_unit="gradient_iterations" if algorithm=="sac" else "optimization_epochs",
                    formal_training_updates=0 if functional else sum(optimizer_counts.values()),fingerprint=fingerprint,device=device,
                    training_seconds=time.perf_counter()-started-evaluation_seconds,evaluation_seconds=evaluation_seconds,
                    rollout_summary=dict(episodes=episodes,last_window_episodes=len(recent),
                                         mean_reward_last_20=sum(recent)/len(recent) if recent else None,
                                         mean_safe_rate_last_20=sum(recent_safe)/len(recent_safe) if recent_safe else None,
                                         mean_accuracy_last_20=sum(recent_accuracy)/len(recent_accuracy) if recent_accuracy else None,
                                         best_mean20=best_mean20 if recent else None),
                    training_exposure=[dict(stage=key[0],num_obstacles=key[1],blocked=key[2],episodes=count) for key,count in sorted(exposure.items())],
                    final=held_out,validation_final=evaluations[-1],best_fixed_eval_success=best,output_dir=str(output.resolve()),
                    note="Functional runs are not performance samples; completed training budget is not task acceptance")
        dump(output/"result.json",result)
        return result
    except BaseException as error:
        dump(output/"failure.json",dict(status="interrupted" if isinstance(error,KeyboardInterrupt) else "failed",error=repr(error),
                                       mode=mode,actual_timesteps=int(agent.num_timesteps) if agent is not None else 0,
                                       optimizer_updates=sum(optimizer_counts.values())))
        raise
    finally:
        if env is not None:
            env.close()
