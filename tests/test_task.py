from copy import deepcopy
import json

import mujoco
import numpy as np
import pytest

from sac_mujoco.config import DEFAULT_CONFIG,ROOT,load_config
from sac_mujoco.envs.panda_paper_like import PandaPaperLikeEnv
from sac_mujoco.rewards import compute_reward


@pytest.fixture
def env():
    value=PandaPaperLikeEnv()
    yield value
    value.close()


def reward_inputs():
    return dict(distance=0.04,previous_distance=0.06,obstacle_distances=[0.1,0.2],collision=False,
                action=np.array([0.2,0,0]),previous_action=np.zeros(3),precision_event=True,truncated=False)


def test_literal_table_six_reward_and_single_scaling():
    cfg=load_config()["reward"];args=reward_inputs()
    value,terms=compute_reward(cfg,**args)
    expected=-500*0.5*0.04**2-12*((1/1.1)**26+(1/1.2)**26)+6*(0.06-0.04)+5*(0.2-0.04)+15-0.2**2
    assert value==pytest.approx(expected*0.1)
    assert value==pytest.approx(sum(terms.values())*0.1)


def test_all_obstacles_sum_but_only_nearest_hard_safety_penalty():
    cfg=load_config()["reward"];args=reward_inputs()
    args["obstacle_distances"]=[0.03];_,one=compute_reward(cfg,**args)
    args["obstacle_distances"]=[0.03]*5;_,five=compute_reward(cfg,**args)
    assert five["obstacle_proximity"]==pytest.approx(5*one["obstacle_proximity"])
    assert five["safety"]==pytest.approx(one["safety"])==pytest.approx(-70*0.04)


def test_collision_and_timeout_have_exact_documented_marginal_costs():
    cfg=load_config()["reward"];args=reward_inputs();args.update(distance=0.2,precision_event=False)
    base,_=compute_reward(cfg,**args)
    args["collision"]=True;collision,_=compute_reward(cfg,**args)
    assert collision-base==pytest.approx(-45*0.1)
    args["truncated"]=True;timeout,_=compute_reward(cfg,**args)
    assert timeout-collision==pytest.approx(-40*0.2*0.1)


def test_original_asset_inertia_and_limits_preserved_only_derived_arm_servo_changed(env):
    original=mujoco.MjModel.from_xml_path(str(ROOT/"assets/franka_emika_panda/scene.xml"))
    assert (env.model.nq,env.model.nv,env.model.nu)==(9,9,8)
    assert np.array_equal(env.model.body_mass[:original.nbody],original.body_mass)
    assert np.array_equal(env.model.body_inertia[:original.nbody],original.body_inertia)
    assert np.array_equal(env.model.jnt_range,original.jnt_range)
    assert np.all(env.model.actuator_gainprm[:7,0]==4500)
    assert np.all(env.model.actuator_biasprm[:7,1]==-4500)
    assert np.all(env.model.actuator_biasprm[:7,2]==-450)
    assert np.array_equal(env.model.actuator_gainprm[7],original.actuator_gainprm[7])


def test_observation_layout_padding_and_actual_physics_steps(env,monkeypatch):
    obs,_=env.reset(seed=7,options={"num_obstacles":1,"blocked":False})
    assert obs.shape==(45,) and obs.dtype==np.float32
    np.testing.assert_allclose(obs[0:3],env.tcp,rtol=1e-6)
    np.testing.assert_allclose(obs[6:9],env.goal-env.tcp,rtol=1e-6)
    assert np.array_equal(obs[12:15],np.zeros(3))
    assert np.array_equal(obs[21:],np.zeros(24))
    original=mujoco.mj_step;calls=[]
    def counted(*args,**kwargs):
        calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(mujoco,"mj_step",counted)
    before=env.tcp.copy();obs,_,_,_,info=env.step(np.array([0.2,-0.1,0.05]))
    assert len(calls)==10 and env.data.time==pytest.approx(0.02)
    np.testing.assert_allclose(obs[3:6],(env.tcp-before)/0.02,rtol=1e-6)
    assert np.isfinite(env.data.qpos).all()


def test_seeded_reset_and_trajectory_reproduce_and_distinct_seeds_differ(env):
    trajectories=[]
    for _ in range(2):
        obs,info=env.reset(seed=19,options={"num_obstacles":3,"blocked":False})
        states=[obs]
        for step in range(20):states.append(env.step(np.array([0.1,0.02,-0.03]))[0])
        trajectories.append(np.stack(states))
    assert np.array_equal(*trajectories)
    other,_=env.reset(seed=20,options={"num_obstacles":3,"blocked":False})
    assert not np.array_equal(other,trajectories[0][0])


def test_precision_bonus_paid_once_and_no_internal_autoreset():
    cfg=load_config();cfg["task"]["max_episode_steps"]=3
    env=PandaPaperLikeEnv(config=cfg,scenario="static_goal_no_obstacles")
    try:
        env.reset(seed=0);goal=env.tcp.copy()
        env.reset(seed=0,options={"goal_position":goal,"num_obstacles":0,"freeze_objects":True})
        _,_,term,trunc,first=env.step(np.zeros(3))
        _,_,_,_,second=env.step(np.zeros(3))
        _,_,term,trunc,last=env.step(np.zeros(3))
        assert first["reward_terms"]["precision_bonus"]==15
        assert second["reward_terms"]["precision_bonus"]==0
        assert not term and trunc and last["is_success"]
        with pytest.raises(RuntimeError,match="reset"):
            env.step(np.zeros(3))
    finally:
        env.close()


def test_blocked_requires_two_obstacles_and_exposes_waypoint(env):
    env.set_curriculum(1)
    obs,info=env.reset(seed=1,options={"num_obstacles":1,"blocked":True})
    assert not info["blocked"]
    obs,info=env.reset(seed=1,options={"num_obstacles":3,"blocked":True})
    assert info["blocked"] and np.linalg.norm(obs[12:15])>0
    assert env._distances().min()>=0.02


def test_native_contact_and_signed_geometry_agree_for_deliberate_overlap(env):
    env.reset(seed=0,options={"num_obstacles":0})
    # Deliberate test-only overlap at the hand's collision geom; no qpos teleport.
    hand=mujoco.mj_name2id(env.model,mujoco.mjtObj.mjOBJ_BODY,"hand")
    geom=next(g for g in env.robot_geoms if env.model.geom_bodyid[g]==hand)
    center=env.data.geom_xpos[geom].copy()
    env.reset(seed=0,options={"num_obstacles":1,"obstacle_positions":[center],"allow_initial_collision":True,"freeze_objects":True})
    assert env._distances()[0]<0
    assert env._native_collision()


def test_effective_config_and_scenario_are_auditable(env):
    metadata=env.comparison_metadata()
    assert len(metadata["task_config_sha256"])==64
    assert metadata["effective_config"]["reward"]["scale"]==0.1
    json.dumps(metadata,allow_nan=False)
    with pytest.raises(ValueError,match="Unknown scenario"):
        PandaPaperLikeEnv(scenario="typo")
