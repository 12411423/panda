import argparse
import csv
import json
from pathlib import Path
import statistics


def compare(paths):
    rows=[];seen=set();fingerprints=set();expected=None
    for path in paths:
        path=Path(path)
        if not (path/"result.json").is_file() or not (path/"manifest.json").is_file():
            raise ValueError(f"Failed/incomplete run cannot be compared: {path}")
        result=json.loads((path/"result.json").read_text());manifest=json.loads((path/"manifest.json").read_text())
        if result["status"]!="completed" or result["mode"]!="formal":
            raise ValueError("Functional checks and incomplete runs are not formal performance samples")
        if result["actual_timesteps"]!=manifest["budget"] or result["fingerprint"]!=manifest["fingerprint"]:
            raise ValueError("Budget or fingerprint mismatch")
        key=(result["algorithm"],result["seed"])
        if key in seen:
            raise ValueError("Duplicate algorithm/seed is not an independent trained policy")
        seen.add(key);fingerprints.add(result["fingerprint"])
        cfg=manifest["effective_config"]
        expected={(a,s) for a in ("sac","ppo") for s in cfg["training"]["seeds"]}
        final=result["final"]
        if final.get("split")!="held_out_final_budget":
            raise ValueError("Final comparison must use the held-out final-budget split")
        groups=final["groups"]
        if [g["num_obstacles"] for g in groups]!=[1,2,3,4,5]:
            raise ValueError("All five obstacle-count strata required")
        cases=[(x["num_obstacles"],x["seed"]) for x in final["episodes"]]
        target={(k,cfg["evaluation"]["test_seed_start"]+k*100000+i) for k in range(1,6) for i in range(cfg["evaluation"]["episodes_per_k"])}
        if len(cases)!=len(set(cases)) or set(cases)!=target:
            raise ValueError("Missing, repeated or unpaired evaluation cases")
        row=dict(algorithm=key[0],seed=key[1],actual_timesteps=result["actual_timesteps"],training_seconds=result["training_seconds"])
        for metric in ["success_rate","reach_rate","no_collision_rate","mean_safe_rate","mean_accuracy","final_distance_mean","position_rmse_mean"]:
            row[metric]=statistics.mean(g[metric] for g in groups)
        rows.append(row)
    if not rows or len(fingerprints)!=1:
        raise ValueError("Task, sources, versions and comparison protocol must be identical")
    if seen!=expected:
        raise ValueError(f"Paired training seed matrix incomplete: missing={sorted(expected-seen)}, extra={sorted(seen-expected)}")
    aggregate={}
    for algorithm in ("sac","ppo"):
        group=[row for row in rows if row["algorithm"]==algorithm]
        metrics={}
        for metric in rows[0]:
            if metric not in {"algorithm","seed","actual_timesteps"}:
                values=[x[metric] for x in group]
                metrics[metric]=dict(mean=statistics.mean(values),std=statistics.stdev(values) if len(values)>1 else None)
        aggregate[algorithm]=dict(training_seed_count=len(group),metrics=metrics)
    return dict(rows=rows,aggregate=aggregate,fingerprint=next(iter(fingerprints)),
                scope="Equal-budget final policies, held-out paired cases; mean/std across training seeds, not episodes")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    result=compare(args.runs)
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    with (args.output/"per_seed.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(result["rows"][0]));writer.writeheader();writer.writerows(result["rows"])
    print(json.dumps(result["aggregate"],indent=2))


if __name__=="__main__":
    main()
