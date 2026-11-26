import argparse
import json
from pathlib import Path

from sac_mujoco.config import DEFAULT_CONFIG,load_config

parser=argparse.ArgumentParser(description="Shared Panda task with explicit SB3 SAC/PPO baselines")
parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
parser.add_argument("--algorithm",choices=["sac","ppo"],default="sac")
parser.add_argument("--steps",type=int)
parser.add_argument("--seed",type=int,default=0)
parser.add_argument("--output-dir",type=Path)
parser.add_argument("--learning-starts",type=int)
parser.add_argument("--device",choices=["cpu","cuda"])
parser.add_argument("--smoke-test",action="store_true",help="Only 32 CPU interaction steps, small buffers/horizon; never a formal result")
parser.add_argument("--dry-run",action="store_true")
args=parser.parse_args()
config=load_config(args.config)
if args.learning_starts is not None:
    if args.algorithm!="sac":
        parser.error("--learning-starts is specific to SAC")
    config["algorithms"]["sac"]["learning_starts"]=args.learning_starts
steps=args.steps if args.steps is not None else config["training"]["steps"]
if args.dry_run:
    print(json.dumps(dict(mode="functional" if args.smoke_test else "formal",algorithm=args.algorithm,seed=args.seed,
                          requested_steps=32 if args.smoke_test else steps,config=config,training_started=False),indent=2))
else:
    from sac_mujoco.training import train
    print(json.dumps(train(args.config,config,algorithm=args.algorithm,steps=steps,seed=args.seed,
                           output_dir=args.output_dir,device=args.device or config["training"]["device"],functional=args.smoke_test),indent=2))
