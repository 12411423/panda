import argparse
import json
from pathlib import Path

from .config import DEFAULT_CONFIG,load_config


def main(kind):
    parser=argparse.ArgumentParser(description=f"Fixed far-regime {kind} evaluation, guide reconstruction")
    parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--algorithm",choices=["sac","ppo"])
    parser.add_argument("--episodes",type=int,default=20)
    parser.add_argument("--seed-start",type=int,default=20000)
    parser.add_argument("--blocked-only",action="store_true")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; select a new path")
    from .evaluation import evaluate_agent,load_checkpoint
    cfg=load_config(args.config)
    agent=load_checkpoint(args.checkpoint,config=cfg,algorithm=args.algorithm)
    result=evaluate_agent(agent,args.config,config=cfg,episodes=args.episodes,seed_start=args.seed_start,
                          obstacle_counts=(2,3,4,5) if args.blocked_only else (1,2,3,4,5),blocked_only=args.blocked_only)
    result.update(view=kind,checkpoint=str(args.checkpoint.resolve()),config=str(args.config.resolve()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result["groups"],indent=2))

