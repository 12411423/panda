"""Bounded CPU integration audit; no policy learning or performance acceptance."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from sac_mujoco.config import DEFAULT_CONFIG,ROOT,file_sha256,load_config
from sac_mujoco.envs.panda_paper_like import PandaPaperLikeEnv
from sac_mujoco.scene import scene_xml


parser=argparse.ArgumentParser()
parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
parser.add_argument("--output",type=Path,required=True)
args=parser.parse_args()
if args.output.exists():
    parser.error("Select a new output file")
cfg=load_config(args.config)
env=PandaPaperLikeEnv(args.config)
records=[]
try:
    check_env(env,skip_render_check=True)
    for k,blocked,seed in [(1,False,3),(3,True,7),(5,True,11)]:
        env.set_curriculum(1)
        obs,info=env.reset(seed=seed,options={"num_obstacles":k,"blocked":blocked})
        maximum_speed=maximum_violation=0.0;minimum_contact=0.0;maximum_step=0.0
        initial=env.tcp;previous=initial.copy();total=0.0
        for index in range(cfg["task"]["max_episode_steps"]):
            action=0.15*np.sin(np.array([1.0,1.3,0.7])*index*env.dt*2*np.pi)
            obs,reward,terminated,truncated,info=env.step(action)
            assert np.isfinite(obs).all() and np.isfinite(reward)
            maximum_speed=max(maximum_speed,float(np.abs(env.data.qvel).max()))
            limits=env.model.jnt_range[env.arm_joints];q=env.data.qpos[env.qadr]
            maximum_violation=max(maximum_violation,float(np.maximum(limits[:,0]-q,q-limits[:,1]).max()))
            minimum_contact=min(minimum_contact,min((float(c.dist) for c in env.data.contact),default=0))
            maximum_step=max(maximum_step,float(np.linalg.norm(env.tcp-previous)));previous=env.tcp
            total+=reward
            assert not terminated and truncated==(index==cfg["task"]["max_episode_steps"]-1)
        records.append(dict(num_obstacles=k,blocked=blocked,seed=seed,steps=env.elapsed_steps,
                            physics_time=float(env.data.time),return_sum=float(total),final_info=info,
                            max_abs_joint_speed=maximum_speed,max_arm_limit_violation=maximum_violation,
                            min_native_contact_distance=minimum_contact,max_tcp_step=maximum_step,
                            tcp_displacement=float(np.linalg.norm(env.tcp-initial)),
                            warnings=[int(w.number) for w in env.data.warning]))
    portable=mujoco.MjModel.from_xml_path(str(ROOT/"assets/scenes/paper_panda.xml"))
    assert (portable.nq,portable.nv,portable.nu)==(9,9,8)
    assert (ROOT/"assets/scenes/paper_panda.xml").read_text()==scene_xml(cfg,portable=True)+"\n"
    provenance=json.loads((ROOT/"assets/PANDA_PROVENANCE.json").read_text())
    unchanged=all(file_sha256(ROOT/"assets/franka_emika_panda"/name)==sha for name,sha in provenance["files"].items())
    assert unchanged
    result=dict(status="passed",gymnasium_check_env=True,official_asset_files=len(provenance["files"]),
                official_assets_unchanged=unchanged,config_sha256=file_sha256(args.config),episodes=records,
                physics_steps=sum(r["steps"] for r in records)*cfg["physics"]["n_substeps"],
                policy_updates=0,formal_training_updates=0,
                note="Sine actuator/IK integration audit, not learned policy or reach/avoidance performance acceptance")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="episodes"},indent=2))
finally:
    env.close()
