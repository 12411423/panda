import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from panda_sim.validation import ROOT, actuator_mapping, asset_hashes, command_at, load_home


@pytest.mark.parametrize("filename", sorted(path.name for path in (ROOT/"assets/franka_emika_panda").glob("*.xml")))
def test_all_official_mjcf_variants_load_with_their_original_assets(filename):
    model = mujoco.MjModel.from_xml_path(str(ROOT/"assets/franka_emika_panda"/filename))
    assert model.nq > 0 and model.nv > 0


def test_local_assets_match_pinned_official_source():
    provenance = json.loads((ROOT/"assets/PANDA_PROVENANCE.json").read_text())
    assert provenance["source_url"] == "https://github.com/google-deepmind/mujoco_menagerie.git"
    assert asset_hashes() == provenance["files"]


def test_joint_servo_and_coupled_gripper_structure():
    model, data = load_home()
    arm, gripper = actuator_mapping(model)
    assert len(arm) == 7
    finger_joints = [i for i in range(model.njnt) if mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,i).startswith("finger_joint")]
    assert len(finger_joints) == 2
    assert all(model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE for j in finger_joints)
    assert model.nu == len(arm)+1
    assert model.actuator_trntype[gripper] == mujoco.mjtTrn.mjTRN_TENDON
    assert model.neq > 0


def test_time_varying_controls_change_real_physics_without_direct_state_assignment():
    model, data = load_home()
    q0 = data.qpos.copy()
    mapping, ctrl = actuator_mapping(model), data.ctrl.copy()
    params = [model.actuator_gainprm.copy(), model.actuator_biasprm.copy(), model.body_mass.copy(), model.body_inertia.copy()]
    for _ in range(500):
        data.ctrl[:] = command_at(model, ctrl, float(data.time), mapping)
        mujoco.mj_step(model, data)
    assert data.time == pytest.approx(500*model.opt.timestep)
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    assert np.max(np.abs(data.qpos-q0)) > 0.1
    for before, after in zip(params,[model.actuator_gainprm, model.actuator_biasprm, model.body_mass, model.body_inertia]):
        assert np.array_equal(before, after)
    # A kinematic refresh after integration must not teleport physical state.
    integrated = data.qpos.copy()
    mujoco.mj_forward(model, data)
    assert np.array_equal(data.qpos, integrated)


def test_entire_eight_second_command_envelope_respects_original_control_bounds():
    model, data = load_home()
    mapping = actuator_mapping(model)
    for t in np.linspace(0,8,401):
        ctrl = command_at(model, data.ctrl, float(t), mapping)
        bounded = model.actuator_ctrllimited.astype(bool)
        assert np.all(ctrl[bounded] >= model.actuator_ctrlrange[bounded,0])
        assert np.all(ctrl[bounded] <= model.actuator_ctrlrange[bounded,1])
