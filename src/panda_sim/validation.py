"""Physical integration of unchanged official position-servo Panda actuators."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "assets/franka_emika_panda/scene.xml"


def model_structure(model):
    joints = []
    for index in range(model.njnt):
        joints.append(dict(name=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index),
                           type=mujoco.mjtJoint(int(model.jnt_type[index])).name,
                           limited=bool(model.jnt_limited[index]),
                           range=model.jnt_range[index].tolist(),
                           qpos_address=int(model.jnt_qposadr[index]),
                           velocity_address=int(model.jnt_dofadr[index])))
    actuators = []
    for index in range(model.nu):
        actuators.append(dict(name=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index),
                             transmission=mujoco.mjtTrn(int(model.actuator_trntype[index])).name,
                             transmission_ids=model.actuator_trnid[index].tolist(),
                             gain_type=mujoco.mjtGain(int(model.actuator_gaintype[index])).name,
                             bias_type=mujoco.mjtBias(int(model.actuator_biastype[index])).name,
                             gainprm=model.actuator_gainprm[index].tolist(),
                             biasprm=model.actuator_biasprm[index].tolist(),
                             ctrl_limited=bool(model.actuator_ctrllimited[index]),
                             ctrl_range=model.actuator_ctrlrange[index].tolist()))
    return dict(nq=model.nq, nv=model.nv, nu=model.nu, njnt=model.njnt,
                neq=model.neq, nmesh=model.nmesh, timestep=float(model.opt.timestep),
                joints=joints, actuators=actuators)


def load_home(path=MODEL):
    model = mujoco.MjModel.from_xml_path(str(Path(path).resolve()))
    data = mujoco.MjData(model)
    home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if home < 0:
        raise ValueError("Official home keyframe is missing")
    # Initialization only; motion below writes ctrl and calls mj_step.
    mujoco.mj_resetDataKeyframe(model, data, home)
    mujoco.mj_forward(model, data)
    return model, data


def actuator_mapping(model):
    arm = {}
    grippers = []
    for actuator in range(model.nu):
        if model.actuator_gaintype[actuator] != mujoco.mjtGain.mjGAIN_FIXED:
            raise ValueError("Expected fixed-gain official servos")
        if model.actuator_biastype[actuator] != mujoco.mjtBias.mjBIAS_AFFINE:
            raise ValueError("Expected affine position/velocity bias")
        if model.actuator_gainprm[actuator, 0] <= 0 or model.actuator_biasprm[actuator, 1] >= 0:
            raise ValueError("Actuator is not the expected positive-gain position servo")
        transmission = model.actuator_trntype[actuator]
        if transmission == mujoco.mjtTrn.mjTRN_JOINT:
            joint = int(model.actuator_trnid[actuator, 0])
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
            if not math.isclose(model.actuator_gainprm[actuator, 0], -model.actuator_biasprm[actuator, 1]):
                raise ValueError("Joint servo ctrl is not in joint-position units")
            arm[name] = (actuator, int(model.jnt_qposadr[joint]))
        elif transmission == mujoco.mjtTrn.mjTRN_TENDON:
            grippers.append(actuator)
        else:
            raise ValueError("Unexpected actuator transmission")
    if set(arm) != {f"joint{i}" for i in range(1, 8)} or len(grippers) != 1:
        raise ValueError("Expected official seven joint servos and one coupled finger servo")
    return arm, grippers[0]


def command_at(model, home_ctrl, seconds, mapping):
    arm, gripper = mapping
    ctrl = home_ctrl.copy()
    envelope = 0.5 * (1 - math.cos(math.pi * min(seconds / 0.5, 1.0)))
    for name, amplitude, period in (("joint1", 0.25, 4.0), ("joint2", 0.12, 6.0), ("joint3", 0.08, 5.0)):
        actuator, _ = arm[name]
        ctrl[actuator] += envelope * amplitude * math.sin(2 * math.pi * seconds / period)
    low, high = model.actuator_ctrlrange[gripper]
    ctrl[gripper] = low + (high-low) * 0.5 * (1 + math.cos(2 * math.pi * seconds / 4.0))
    mask = model.actuator_ctrllimited.astype(bool)
    if np.any(ctrl[mask] < model.actuator_ctrlrange[mask, 0]) or np.any(ctrl[mask] > model.actuator_ctrlrange[mask, 1]):
        raise ValueError("Test command exceeds official control range")
    return ctrl


def asset_hashes():
    folder = ROOT / "assets/franka_emika_panda"
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def simulate(config, output, backend, video=True):
    import imageio_ffmpeg

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    hashes = asset_hashes()
    expected_hashes = json.loads((ROOT/"assets/PANDA_PROVENANCE.json").read_text())["files"]
    if hashes != expected_hashes:
        raise ValueError("Official assets differ from their verified provenance")
    model, data = load_home(ROOT/config["model"])
    structure = model_structure(model)
    (output/"model_structure.json").write_text(json.dumps(structure, indent=2))
    mapping = actuator_mapping(model)
    home_ctrl = data.ctrl.copy()
    dt, duration = float(model.opt.timestep), config["duration_seconds"]
    steps = round(duration/dt)
    if not math.isclose(steps*dt, duration):
        raise ValueError("Test duration must be a whole number of original physics steps")
    frames_expected = round(duration*config["video_fps"])
    qpos, qvel, controls, hand_positions, times = [], [], [], [], []
    contact_distances, max_step_delta = [], 0.0
    previous = data.qpos.copy()
    hand = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
    if hand < 0:
        raise ValueError("Official hand body not found; no invented TCP site is added")
    renderer, writer = None, None
    frames, frame_times = 0, []
    first_frame, middle_frame = None, None
    try:
        if video:
            renderer = mujoco.Renderer(model, width=config["width"], height=config["height"])
            writer = imageio_ffmpeg.write_frames(
                str(output/"panda_motion.mp4"), (config["width"], config["height"]),
                fps=config["video_fps"], codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
                output_params=["-threads", "1", "-preset", "fast", "-movflags", "+faststart"],
                ffmpeg_log_level="warning")
            writer.send(None)
        for step in range(steps):
            if step % config["control_substeps"] == 0:
                data.ctrl[:] = command_at(model, home_ctrl, float(data.time), mapping)
            mujoco.mj_step(model, data)
            # Refresh derived kinematics/contacts for the integrated state.
            # This does not assign qpos/qvel and does not advance simulation time.
            mujoco.mj_forward(model, data)
            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                raise RuntimeError(f"Nonfinite physics state at step {step+1}")
            max_step_delta = max(max_step_delta, float(np.max(np.abs(data.qpos-previous))))
            previous = data.qpos.copy()
            qpos.append(data.qpos.copy()); qvel.append(data.qvel.copy()); controls.append(data.ctrl.copy())
            hand_positions.append(data.xpos[hand].copy()); times.append(float(data.time))
            if data.ncon:
                contact_distances.extend(float(data.contact[i].dist) for i in range(data.ncon))
            if renderer is not None and frames < frames_expected and data.time+1e-9 >= (frames+1)/config["video_fps"]:
                # State is rendered after real integration, never via qpos teleport.
                renderer.update_scene(data)
                frame = renderer.render().copy()
                if frame.shape != (config["height"], config["width"], 3) or frame.std() == 0:
                    raise RuntimeError("Renderer returned an empty/constant RGB frame")
                if first_frame is None:
                    first_frame = frame
                if frames == frames_expected//2:
                    middle_frame = frame
                writer.send(frame); frames += 1; frame_times.append(float(data.time))
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
    qpos, qvel, controls, hand_positions = map(np.asarray, (qpos, qvel, controls, hand_positions))
    np.savez_compressed(output/"trajectory.npz", time=times, qpos=qpos, qvel=qvel,
                        ctrl=controls, hand_body_position=hand_positions, frame_times=frame_times)
    span = np.ptp(qpos, axis=0)
    limits = []
    for joint in range(model.njnt):
        if model.jnt_limited[joint]:
            address = model.jnt_qposadr[joint]
            low, high = model.jnt_range[joint]
            limits.append(max(0.0, float(low-qpos[:, address].min()), float(qpos[:, address].max()-high)))
    min_contact = min(contact_distances) if contact_distances else None
    metrics = dict(physics_steps=steps, simulation_seconds=float(data.time),
                   max_abs_qvel=float(np.max(np.abs(qvel))), max_physics_step_qpos_delta=max_step_delta,
                   qpos_range_by_joint=span.tolist(), max_joint_limit_violation=max(limits, default=0.0),
                   min_contact_distance=min_contact, max_contact_penetration=max(0.0, -min_contact) if min_contact is not None else 0.0,
                   sampled_contact_count=len(contact_distances),
                   max_hand_body_displacement=float(np.linalg.norm(hand_positions-hand_positions[0], axis=1).max()),
                   qpos_second_difference_rms=float(np.sqrt(np.mean(np.diff(qpos, n=2, axis=0)**2))),
                   warning_counts=[int(warning.number) for warning in data.warning],
                   control_dt=dt*config["control_substeps"], frame_count=frames)
    thresholds = config["checks"]
    checks = dict(finite_state=True, no_mujoco_warnings=not any(metrics["warning_counts"]),
                  velocity_bounded=metrics["max_abs_qvel"] <= thresholds["max_abs_velocity"],
                  joint_limits=metrics["max_joint_limit_violation"] <= thresholds["max_joint_limit_violation"],
                  penetration=metrics["max_contact_penetration"] <= thresholds["max_contact_penetration"],
                  continuous_motion=max_step_delta <= thresholds["max_physics_step_position_change"],
                  arm_actuator_motion=bool(max(span[address] for _, address in mapping[0].values()) >= thresholds["min_arm_motion_range"]),
                  finger_actuator_motion=bool(min(span[model.jnt_qposadr[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name)]] for name in ("finger_joint1", "finger_joint2")) >= thresholds["min_finger_motion_range"]),
                  assets_unchanged=asset_hashes()==hashes,
                  video_frames=(frames == frames_expected) if video else True)
    if first_frame is not None:
        import imageio.v3 as iio
        iio.imwrite(output/"first_frame.png", first_frame)
        iio.imwrite(output/"middle_frame.png", middle_frame)
        checks["rendered_motion"] = bool(np.mean(np.abs(first_frame.astype(float)-middle_frame.astype(float))) > 0.05)
    result = dict(status="passed" if all(checks.values()) else "failed", backend=backend,
                  model=str(MODEL), mujoco=mujoco.__version__, structure=structure,
                  metrics=metrics, thresholds=thresholds, checks=checks,
                  scope="Original model actuator integration; no RL, reward, IK, grasping or dynamic obstacles")
    (output/"result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return result

