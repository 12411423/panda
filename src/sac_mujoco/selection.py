"""Guide Table 9 demonstration filters; selected clips are not test statistics."""
import numpy as np


def demo_eligible(episode, *, block_thresh=0.18, min_block=3, min_dist=0.35,
                  reach_tol=0.10, final_tol=0.07):
    initial=episode["initial"]
    start=np.asarray(initial["tcp"]);goal=np.asarray(initial["goal"])
    obstacles=np.asarray(initial["obstacles"]);delta=goal-start
    distance=float(np.linalg.norm(delta))
    if distance==0 or not len(obstacles):
        return False
    t=np.clip((obstacles-start)@delta/(distance*distance),0,1)
    blocked_count=int(np.sum(np.linalg.norm(obstacles-(start+t[:,None]*delta),axis=1)<block_thresh))
    return bool(initial["blocked"] and blocked_count>=min_block and distance>=min_dist
                and episode["no_collision"] and episode["min_goal_distance"]<=reach_tol
                and episode["final_distance"]<=final_tol)
