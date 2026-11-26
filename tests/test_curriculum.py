from copy import deepcopy
import json

import numpy as np
import pytest

from sac_mujoco.config import ROOT,DEFAULT_CONFIG,file_sha256,load_config
from sac_mujoco.curriculum import curriculum_state
from sac_mujoco.envs.panda_paper_like import PandaPaperLikeEnv
from sac_mujoco.evaluation import evaluate_agent

NEW=ROOT/'configs/panda_v14_curriculum.yaml'


def test_stages_hold_hard_distribution_before_training_ends():
    cfg=load_config(NEW)
    for progress,index,maximum,radius,probability in [(0,0,3,[0.1,0.2],0),(1/3,1,5,[0.2,0.3],0),(2/3,2,5,[0.3,0.35],0.3),(0.999,2,5,[0.3,0.35],0.3)]:
        state=curriculum_state(cfg,progress)
        assert state==dict(stage=index,max_obstacles=maximum,target_radius=radius,blocked_probability=probability)
    # Actual reset order in SB3: callback from previous step prepares reset.
    stages=[curriculum_state(cfg,episode*250/300000)['stage'] for episode in range(1200)]
    assert [stages.count(i) for i in range(3)]==[400,400,400]
    assert all(curriculum_state(cfg,episode*250/300000)['max_obstacles']==5 for episode in range(400,1200))


def test_all_five_slots_actually_sampled_during_middle_stage():
    env=PandaPaperLikeEnv(NEW)
    try:
        env.set_curriculum(0.5);seen=set()
        for seed in range(40):
            obs,info=env.reset(seed=seed)
            seen.add(info['num_obstacles'])
            assert info['curriculum_stage']==1 and not info['blocked']
            assert 0.2-1e-7<=np.linalg.norm(obs[6:9])<=0.3+1e-7
        assert seen=={1,2,3,4,5}
    finally:env.close()


def test_legacy_far_benchmark_initial_cases_match_saved_training_validation():
    data=json.loads((ROOT/'runs/scheduled_20261117_040000/sac_seed0/evaluation_300000.json').read_text())
    env=PandaPaperLikeEnv(evaluation=True)
    try:
        for episode in data['episodes']:
            obs,info=env.reset(seed=episode['seed'],options={'num_obstacles':episode['num_obstacles']})
            expected=episode['initial']
            np.testing.assert_array_equal(env.goal,expected['goal'])
            np.testing.assert_array_equal(env.obstacles[:episode['num_obstacles']],expected['obstacles'])
            assert info['blocked']==expected['blocked']
    finally:env.close()


def test_new_training_config_uses_original_far_benchmark_and_rejects_tampering(monkeypatch):
    import sac_mujoco.evaluation as evaluation
    cfg=load_config(NEW);captured={}
    class Capture:
        def __init__(self,path,config,evaluation):
            captured.update(path=path,config=config)
            raise RuntimeError('captured before any rollout')
    monkeypatch.setattr(evaluation,'PandaPaperLikeEnv',Capture)
    with pytest.raises(RuntimeError,match='captured'):
        evaluate_agent(None,NEW,config=cfg,episodes=1)
    assert captured['path']==DEFAULT_CONFIG
    assert captured['config']['curriculum'].get('stages') is None
    assert captured['config']['curriculum']['far_target_radius']==[0.3,0.4]
    bad=deepcopy(cfg);bad['evaluation']['task_config_sha256']='bad'
    with pytest.raises(ValueError,match='benchmark'):
        evaluate_agent(None,NEW,config=bad,episodes=1)


def test_malformed_curriculum_is_rejected(tmp_path):
    import yaml
    cfg=load_config(NEW);cfg['curriculum']['stages'][1]['start']=0
    p=tmp_path/'invalid.yaml';p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError,match='stage starts'):
        load_config(p)
