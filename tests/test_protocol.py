from copy import deepcopy
import importlib.util
import json

import mujoco
import numpy as np
import pytest

from sac_mujoco.config import DEFAULT_CONFIG,ROOT,load_config
from sac_mujoco.envs.panda_paper_like import PandaPaperLikeEnv
from sac_mujoco.evaluation import evaluate_agent
from sac_mujoco.selection import demo_eligible


def test_jacobian_matches_tcp_finite_difference_without_using_it_for_motion():
    env=PandaPaperLikeEnv()
    try:
        env.reset(seed=4,options={"num_obstacles":0})
        jac=np.zeros((3,env.model.nv));mujoco.mj_jacSite(env.model,env.data,jac,None,env.tcp_site)
        # Offline derivative check on separate MjData, never an environment step.
        eps=1e-6;numeric=[]
        for address in env.qadr:
            plus=mujoco.MjData(env.model);minus=mujoco.MjData(env.model)
            mujoco.mj_copyData(plus,env.model,env.data);mujoco.mj_copyData(minus,env.model,env.data)
            plus.qpos[address]+=eps;minus.qpos[address]-=eps
            mujoco.mj_forward(env.model,plus);mujoco.mj_forward(env.model,minus)
            numeric.append((plus.site_xpos[env.tcp_site]-minus.site_xpos[env.tcp_site])/(2*eps))
        np.testing.assert_allclose(jac[:,env.dofadr],np.array(numeric).T,atol=1e-8)
        assert env.data.time==0
    finally:
        env.close()


def test_evaluation_uses_episode_denominators_and_fixed_seed_pairs(monkeypatch):
    import sac_mujoco.evaluation as evaluation
    class FakeEnv:
        def __init__(self,*a,**kw):
            self.config={"task":{"accuracy_tolerance":0.05,"max_episode_steps":2}}
            self.tcp=np.zeros(3);self.goal=np.ones(3);self.obstacles=np.ones((5,3));self.waypoint=np.zeros(3);self.blocked=False
        def set_curriculum(self,value):assert value==1
        def reset(self,seed,options):self.index=0;self.bad=bool(seed%2);return np.zeros(45),{}
        def step(self,action):
            self.index+=1
            # One of two episodes touches on only its first step: safe=0.75 vs no_collision=0.5.
            collision=self.bad and self.index==1
            info=dict(collision=collision,distance=0.04,min_distance=-0.001 if collision else 0.1,
                      reached=True,no_collision=not self.bad,is_success=not self.bad,waypoint_active=False)
            return np.zeros(45),1.0,False,self.index==2,info
        def close(self):pass
    class Agent:
        def predict(self,obs,deterministic):assert deterministic;return np.zeros(3),None
    monkeypatch.setattr(evaluation,"PandaPaperLikeEnv",FakeEnv)
    result=evaluate_agent(Agent(),DEFAULT_CONFIG,episodes=2,seed_start=20,obstacle_counts=(1,))
    group=result["groups"][0]
    assert group["mean_safe_rate"]==0.75 and group["no_collision_rate"]==0.5
    assert group["success_rate"]==0.5 and group["reach_rate"]==1
    assert [x["seed"] for x in result["episodes"]]==[100020,100021]
    assert all(x["steps"]==2 and x["truncated"] for x in result["episodes"])


def test_demo_filter_requires_blockage_arrival_settling_and_no_collision():
    episode=dict(initial=dict(tcp=[0,0,0],goal=[0.4,0,0],obstacles=[[0.2,0,0],[0.2,0.1,0],[0.2,-0.1,0]],blocked=True),
                 no_collision=True,min_goal_distance=0.04,final_distance=0.06)
    assert demo_eligible(episode)
    for key,value in [("no_collision",False),("min_goal_distance",0.11),("final_distance",0.08)]:
        other=deepcopy(episode);other[key]=value
        assert not demo_eligible(other)
    other=deepcopy(episode);other["initial"]["blocked"]=False
    assert not demo_eligible(other)


def test_comparison_rejects_functional_checks_and_repeated_policies(tmp_path):
    spec=importlib.util.spec_from_file_location("compare_panda",ROOT/"compare_panda.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    run=tmp_path/"run";run.mkdir()
    manifest=dict(budget=600000,fingerprint="same",effective_config=load_config())
    (run/"manifest.json").write_text(json.dumps(manifest))
    result=dict(status="functional_passed",mode="functional")
    (run/"result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError,match="Functional"):
        module.compare([run])
    cfg=manifest["effective_config"]
    group=dict(success_rate=0,reach_rate=0,no_collision_rate=1,mean_safe_rate=1,mean_accuracy=0,final_distance_mean=0.3,position_rmse_mean=0.3)
    result.update(status="completed",mode="formal",actual_timesteps=600000,fingerprint="same",algorithm="sac",seed=0,training_seconds=1,
                  final=dict(split="held_out_final_budget",groups=[dict(num_obstacles=k,**group) for k in range(1,6)],
                             episodes=[dict(num_obstacles=k,seed=cfg["evaluation"]["test_seed_start"]+k*100000+i) for k in range(1,6) for i in range(20)]))
    (run/"result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError,match="Duplicate"):
        module.compare([run,run])
    with pytest.raises(ValueError,match="matrix incomplete"):
        module.compare([run])
