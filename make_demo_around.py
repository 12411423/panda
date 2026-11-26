"""Explicitly selected blocked successes; never silently substitute easy episodes."""
import argparse
import json
import os
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("--config",type=Path,default=Path(__file__).resolve().parent/"configs/panda_v13.yaml")
parser.add_argument("--checkpoint",type=Path,required=True)
parser.add_argument("--algorithm",choices=["sac","ppo"])
parser.add_argument("--k",type=int,default=5)
parser.add_argument("--scan",type=int,default=300)
parser.add_argument("--max-render",type=int,default=4)
parser.add_argument("--seed-start",type=int,default=20000)
parser.add_argument("--block-thresh",type=float,default=0.18)
parser.add_argument("--min-block",type=int,default=3)
parser.add_argument("--min-dist",type=float,default=0.35)
parser.add_argument("--reach-tol",type=float,default=0.10)
parser.add_argument("--final-tol",type=float,default=0.07)
parser.add_argument("--output",type=Path,required=True)
args=parser.parse_args()
if not 2<=args.k<=5 or args.scan<1 or args.max_render<1:
    parser.error("Need k=2..5 and positive scan/max-render")
if min(args.block_thresh,args.min_dist,args.reach_tol,args.final_tol)<=0 or not 1<=args.min_block<=args.k:
    parser.error("Need positive tolerances and 1 <= min-block <= k")
selection=args.output.with_suffix(".selection.json")
if selection.exists() or args.output.exists():
    parser.error("Output already exists")
os.environ["MUJOCO_GL"]="egl";os.environ["PYOPENGL_PLATFORM"]="egl"
os.environ.pop("DISPLAY",None);os.environ.pop("WAYLAND_DISPLAY",None)
from sac_mujoco.config import load_config
from sac_mujoco.evaluation import evaluate_agent,load_checkpoint
from sac_mujoco.rendering import render_rollouts
from sac_mujoco.selection import demo_eligible
cfg=load_config(args.config);agent=load_checkpoint(args.checkpoint,config=cfg,algorithm=args.algorithm)
result=evaluate_agent(agent,args.config,config=cfg,episodes=args.scan,seed_start=args.seed_start,obstacle_counts=(args.k,),blocked_only=True)
filters=dict(block_thresh=args.block_thresh,min_block=args.min_block,min_dist=args.min_dist,
             reach_tol=args.reach_tol,final_tol=args.final_tol)
seeds=[x["seed"] for x in result["episodes"] if demo_eligible(x,**filters)][:args.max_render]
args.output.parent.mkdir(parents=True,exist_ok=True)
selection.write_text(json.dumps(dict(selected_seeds=seeds,scanned=args.scan,filters=filters,biased_demo_selection=True,
                                     result="selected_successes" if seeds else "no_blocked_success_found",evaluation=result),indent=2))
if seeds:
    print(json.dumps(render_rollouts(config_path=args.config,config=cfg,agent=agent,seeds=seeds,
                                    num_obstacles=args.k,output=args.output,blocked=True),indent=2))
else:
    print("No blocked successful episode found; selection JSON saved. No easy-episode fallback video generated.")
