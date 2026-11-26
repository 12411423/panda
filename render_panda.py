import argparse
import json
import os
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("--config",type=Path,default=Path(__file__).resolve().parent/"configs/panda_v13.yaml")
controller=parser.add_mutually_exclusive_group(required=True)
controller.add_argument("--checkpoint",type=Path)
controller.add_argument("--untrained-demo",action="store_true")
parser.add_argument("--algorithm",choices=["sac","ppo"])
parser.add_argument("--episodes",type=int,default=3)
parser.add_argument("--num-obstacles",type=int,default=5)
parser.add_argument("--seed",type=int,default=42)
parser.add_argument("--blocked",action="store_true")
parser.add_argument("--max-steps",type=int)
parser.add_argument("--backend",choices=["egl","glfw"],default="egl")
parser.add_argument("--output",type=Path,required=True)
args=parser.parse_args()
if args.episodes<1 or args.max_steps is not None and args.max_steps<1:
    parser.error("Episode/step counts must be positive")
os.environ["MUJOCO_GL"]=args.backend
if args.backend=="egl":
    os.environ.pop("DISPLAY",None);os.environ.pop("WAYLAND_DISPLAY",None);os.environ["PYOPENGL_PLATFORM"]="egl"
else:
    os.environ.pop("PYOPENGL_PLATFORM",None)
from sac_mujoco.config import load_config
from sac_mujoco.evaluation import load_checkpoint
from sac_mujoco.rendering import render_rollouts
cfg=load_config(args.config)
agent=load_checkpoint(args.checkpoint,config=cfg,algorithm=args.algorithm) if args.checkpoint else None
print(json.dumps(render_rollouts(config_path=args.config,config=cfg,agent=agent,
                                 seeds=range(args.seed,args.seed+args.episodes),num_obstacles=args.num_obstacles,
                                 output=args.output,blocked=args.blocked,max_steps=args.max_steps),indent=2))

