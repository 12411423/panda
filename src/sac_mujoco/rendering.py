import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from .envs.panda_paper_like import PandaPaperLikeEnv


def render_rollouts(*, config_path, config, agent, seeds, num_obstacles, output, blocked=False,max_steps=None):
    output=Path(output)
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError("Video or sidecar already exists")
    output.parent.mkdir(parents=True,exist_ok=True)
    env=PandaPaperLikeEnv(config_path,config=config,evaluation=True,render_mode="rgb_array")
    writer=None;records=[];total_frames=0
    try:
        fps=round(1/env.dt)
        writer=imageio_ffmpeg.write_frames(str(output),(640,480),fps=fps,codec="libx264",pix_fmt_out="yuv420p",
                                          output_params=["-threads","1","-movflags","+faststart"],ffmpeg_log_level="warning")
        writer.send(None)
        for seed in seeds:
            obs,info=env.reset(seed=int(seed),options={"num_obstacles":num_obstacles,"blocked":blocked})
            steps=0;done=False
            while not done and (max_steps is None or steps<max_steps):
                if agent is None:
                    # Labeled open-loop actuator/IK demo, never a trained success claim.
                    action=0.08*np.sin(np.array([1,1.3,0.7])*steps*env.dt*2*np.pi)
                else:
                    action,_=agent.predict(obs,deterministic=True)
                obs,reward,terminated,truncated,info=env.step(action)
                writer.send(env.render());steps+=1;total_frames+=1
                done=terminated or truncated
            records.append(dict(seed=int(seed),steps=steps,complete=bool(done),success=bool(info["is_success"]) if done else None,
                                collision_free=info["no_collision"],final_distance=info["distance"]))
    finally:
        if writer is not None:
            writer.close()
        env.close()
    result=dict(implementation="guide_reconstruction_v1",controller="trained_deterministic_policy" if agent is not None else "untrained_sine_demo",
                fps=fps,frames=total_frames,episodes=records,video=str(output.resolve()),num_obstacles=num_obstacles,
                note="Demonstration video is not an independent or unbiased performance evaluation")
    output.with_suffix(".json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result

