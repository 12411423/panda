"""45D/3D MuJoCo task rebuilt from the guide, with explicit assumptions in YAML."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from sac_mujoco.config import DEFAULT_CONFIG, ROOT, file_sha256, load_config
from sac_mujoco.rewards import compute_reward
from sac_mujoco.scene import scene_xml
from sac_mujoco.curriculum import curriculum_state

SCENARIOS = {"dynamic_goal_dynamic_obstacles", "static_goal_static_obstacles", "static_goal_no_obstacles"}


class PandaPaperLikeEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, config_path=DEFAULT_CONFIG, *, config=None, scenario=None,
                 render_mode=None, evaluation=False):
        self.config_path = Path(config_path).resolve()
        self.config = deepcopy(config) if config is not None else load_config(self.config_path)
        self.scenario = scenario or self.config["task"]["scenario"]
        if self.scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {self.scenario}")
        if render_mode not in (None,"rgb_array"):
            raise ValueError("This task supports rgb_array; the foundation viewer is a separate tool")
        self.render_mode = render_mode
        self.model = mujoco.MjModel.from_xml_string(scene_xml(self.config))
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep*self.config["physics"]["n_substeps"]
        self.metadata = {**self.metadata,"render_fps":round(1/self.dt)}
        self.observation_space = spaces.Box(-np.inf,np.inf,shape=(45,),dtype=np.float32)
        self.action_space = spaces.Box(-1.0,1.0,shape=(3,),dtype=np.float32)
        self.evaluation = bool(evaluation)
        self.curriculum_progress = 1.0 if evaluation else 0.0
        self.arm_joints = np.array([self._id(mujoco.mjtObj.mjOBJ_JOINT,f"joint{i}") for i in range(1,8)])
        self.qadr = self.model.jnt_qposadr[self.arm_joints]
        self.dofadr = self.model.jnt_dofadr[self.arm_joints]
        self.arm_actuators = np.array([self._id(mujoco.mjtObj.mjOBJ_ACTUATOR,f"actuator{i}") for i in range(1,8)])
        self.gripper = self._id(mujoco.mjtObj.mjOBJ_ACTUATOR,"actuator8")
        self.tcp_site = self._id(mujoco.mjtObj.mjOBJ_SITE,"tcp")
        self.obstacle_geoms = [self._id(mujoco.mjtObj.mjOBJ_GEOM,f"obstacle{i}_geom") for i in range(5)]
        self.obstacle_mocaps = [int(self.model.body_mocapid[self._id(mujoco.mjtObj.mjOBJ_BODY,f"obstacle{i}")]) for i in range(5)]
        self.goal_mocap = int(self.model.body_mocapid[self._id(mujoco.mjtObj.mjOBJ_BODY,"goal")])
        self.waypoint_mocap = int(self.model.body_mocapid[self._id(mujoco.mjtObj.mjOBJ_BODY,"waypoint")])
        robot_bodies = set()
        root_body = self._id(mujoco.mjtObj.mjOBJ_BODY,"link0")
        for body in range(1,self.model.nbody):
            ancestor = body
            while ancestor and ancestor != root_body:
                ancestor = int(self.model.body_parentid[ancestor])
            if ancestor == root_body:
                robot_bodies.add(body)
        self.robot_geoms = [i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] in robot_bodies
                            and (self.model.geom_contype[i] or self.model.geom_conaffinity[i])]
        self._robot_set = set(self.robot_geoms)
        self._renderer = None
        self._done = True

    def _id(self, kind, name):
        value = mujoco.mj_name2id(self.model,kind,name)
        if value < 0:
            raise ValueError(f"Missing model element {name}")
        return value

    @property
    def tcp(self):
        return self.data.site_xpos[self.tcp_site].copy()

    def set_curriculum(self, progress):
        if not math.isfinite(progress) or not 0 <= progress <= 1:
            raise ValueError("Curriculum progress must be in [0,1]")
        # Applied on reset; no mid-episode scene/goal-distribution changes.
        self.curriculum_progress = float(progress)

    def comparison_metadata(self):
        reset_pose="custom_qpos" if self.config["control"].get("reset_qpos") is not None else "official_home"
        return dict(implementation="guide_reconstruction_v1",task_config_sha256=file_sha256(self.config_path),
                    scenario=self.scenario,effective_config=deepcopy(self.config),
                    observation_layout=["tcp[3]","tcp_velocity[3]","goal_relative[3]","goal_velocity[3]",
                                        "waypoint_relative[3]","five_obstacles_relative_and_velocity[30]"],
                    reset_pose=reset_pose,distance_metric="minimum signed enabled robot collision geom to obstacle sphere",
                    evaluation=self.evaluation,initial_curriculum=self.curriculum_progress)

    def _distances(self):
        return np.array([min(mujoco.mj_geomDistance(self.model,self.data,robot,self.obstacle_geoms[i],10.0,None)
                             for robot in self.robot_geoms) for i in range(self.num_obstacles)],dtype=float)

    def _native_collision(self):
        obstacles=set(self.obstacle_geoms[:self.num_obstacles])
        for contact in self.data.contact:
            a,b=int(contact.geom1),int(contact.geom2)
            if contact.dist <= 0 and ((a in self._robot_set and b in obstacles) or (b in self._robot_set and a in obstacles)):
                return True
        return False

    def _objects_at(self, time):
        if self.dynamic:
            goal_arg=2*np.pi*self.config["task"]["goal_motion_frequency"]*time+self.goal_phase
            obstacle_arg=2*np.pi*self.config["task"]["obstacle_motion_frequency"]*time+self.obstacle_phase
            self.goal=self.goal_base+self.goal_amplitude*(np.sin(goal_arg)-np.sin(self.goal_phase))
            self.goal_velocity=self.goal_amplitude*(2*np.pi*self.config["task"]["goal_motion_frequency"])*np.cos(goal_arg)
            self.obstacles=self.obstacle_base+self.obstacle_amplitude*(np.sin(obstacle_arg)-np.sin(self.obstacle_phase))
            self.obstacle_velocity=self.obstacle_amplitude*(2*np.pi*self.config["task"]["obstacle_motion_frequency"])*np.cos(obstacle_arg)
        else:
            self.goal=self.goal_base.copy();self.goal_velocity=np.zeros(3)
            self.obstacles=self.obstacle_base.copy();self.obstacle_velocity=np.zeros((5,3))
        self.data.mocap_pos[self.goal_mocap]=self.goal
        self.data.mocap_pos[self.waypoint_mocap]=self.waypoint if self.waypoint_active else [5,0,-5]
        for i,mocap in enumerate(self.obstacle_mocaps):
            self.data.mocap_pos[mocap]=self.obstacles[i] if i<self.num_obstacles else [5+i,0,-5]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options=options or {}
        unknown=set(options)-{"num_obstacles","blocked","goal_position","obstacle_positions","freeze_objects","allow_initial_collision"}
        if unknown:
            raise ValueError(f"Unknown reset options: {unknown}")
        mujoco.mj_resetDataKeyframe(self.model,self.data,self._id(mujoco.mjtObj.mjOBJ_KEY,"home"))
        reset_qpos=self.config["control"].get("reset_qpos")
        if reset_qpos is not None:
            q=np.asarray(reset_qpos,dtype=float)
            if len(q)==7:
                self.data.qpos[self.qadr]=q
            elif len(q)==self.model.nq:
                self.data.qpos[:]=q
            else:
                raise ValueError("control.reset_qpos must have length 7 or model.nq")
            self.data.qvel[:]=0.0
            self.data.ctrl[self.arm_actuators]=self.data.qpos[self.qadr]
        self.data.ctrl[self.gripper]=self.config["control"]["gripper_ctrl"]
        mujoco.mj_forward(self.model,self.data)
        start=self.tcp
        p=self.curriculum_progress;task=self.config["task"];course=self.config["curriculum"]
        self.curriculum_state=curriculum_state(self.config,p)
        default_k=0 if self.scenario=="static_goal_no_obstacles" else int(self.np_random.integers(1,self.curriculum_state['max_obstacles']+1))
        self.num_obstacles=int(options.get("num_obstacles",default_k))
        if not 0 <= self.num_obstacles <= 5:
            raise ValueError("num_obstacles must be between 0 and 5")
        probability=self.curriculum_state['blocked_probability']
        self.blocked=bool(options.get("blocked",self.np_random.random()<probability)) and self.num_obstacles>=2
        low,high=np.array(task["workspace_low"]),np.array(task["workspace_high"])
        radii=np.array(self.curriculum_state['target_radius'])
        self.goal_phase=self.np_random.uniform(0,2*np.pi,3)
        self.obstacle_phase=self.np_random.uniform(0,2*np.pi,(5,3))
        self.goal_amplitude=np.full(3,task["goal_motion_amplitude"])
        self.obstacle_amplitude=np.full((5,3),task["obstacle_motion_amplitude"])
        self.obstacle_amplitude[self.num_obstacles:]=0
        self.dynamic=self.scenario=="dynamic_goal_dynamic_obstacles" and not options.get("freeze_objects",False)
        sampling_mode=task.get("obstacle_sampling_mode","corridor")
        min_goal_obs_dist=float(task.get("min_goal_obstacle_distance",0.0))
        min_robot_clearance=float(task.get("min_initial_robot_clearance",0.02))
        min_obs_sep=float(task.get("min_obstacle_separation",0.0))
        max_attempts=2000 if (sampling_mode!="corridor" or min_goal_obs_dist>0 or min_obs_sep>0 or min_robot_clearance>0.02) else 500
        for attempt in range(max_attempts):
            if "goal_position" in options:
                self.goal_base=np.asarray(options["goal_position"],dtype=float)
                if self.goal_base.shape!=(3,) or not np.isfinite(self.goal_base).all() or np.any(self.goal_base<low) or np.any(self.goal_base>high):
                    raise ValueError("Explicit goal must be finite and inside workspace")
            else:
                direction=self.np_random.normal(size=3);direction/=np.linalg.norm(direction)
                self.goal_base=start+direction*self.np_random.uniform(*radii)
                if np.any(self.goal_base<low+2*self.goal_amplitude) or np.any(self.goal_base>high-2*self.goal_amplitude):
                    continue
            self.obstacle_base=np.zeros((5,3))
            delta=self.goal_base-start
            lateral=np.cross(delta,[0,0,1])
            if np.linalg.norm(lateral)<1e-8:
                lateral=np.array([0,1,0.0])
            lateral/=np.linalg.norm(lateral)
            if self.blocked:
                center=start+0.5*delta
                offsets=(np.arange(self.num_obstacles)-(self.num_obstacles-1)/2)*course["wall_spacing"]
                for i,offset in enumerate(offsets):
                    self.obstacle_base[i]=center+offset*lateral
                side=self.np_random.choice([-1,1])
                self.waypoint=center+side*lateral*(max(abs(offsets))+course["waypoint_clearance"])
                self.waypoint=np.clip(self.waypoint,low,high)
            elif sampling_mode=="workspace_scatter":
                if "obstacle_positions" not in options and self.num_obstacles>0:
                    obs_margin=float(task["obstacle_radius"])+float(task["obstacle_motion_amplitude"])
                    box_low=np.maximum(low+obs_margin,np.minimum(start,self.goal_base)-0.22)
                    box_high=np.minimum(high-obs_margin,np.maximum(start,self.goal_base)+0.22)
                    for i in range(self.num_obstacles):
                        self.obstacle_base[i]=self.np_random.uniform(box_low,box_high)
                self.waypoint=np.zeros(3)
            else:
                for i in range(self.num_obstacles):
                    self.obstacle_base[i]=start+self.np_random.uniform(0.2,0.8)*delta+self.np_random.normal(0,0.12,3)
                self.waypoint=np.zeros(3)
            if "obstacle_positions" in options:
                explicit=np.asarray(options["obstacle_positions"],dtype=float)
                if explicit.shape!=(self.num_obstacles,3) or not np.isfinite(explicit).all():
                    raise ValueError("Explicit obstacles must have shape (k,3) and be finite")
                self.obstacle_base[:self.num_obstacles]=explicit
            if np.any(self.obstacle_base[:self.num_obstacles]<low) or np.any(self.obstacle_base[:self.num_obstacles]>high):
                if "obstacle_positions" in options:
                    raise ValueError("Explicit obstacles outside workspace")
                continue
            if "obstacle_positions" not in options and self.num_obstacles>0:
                active_obs=self.obstacle_base[:self.num_obstacles]
                if min_goal_obs_dist>0 and np.min(np.linalg.norm(active_obs-self.goal_base,axis=1))<min_goal_obs_dist:
                    continue
                if min_obs_sep>0 and self.num_obstacles>=2 and not self.blocked:
                    diffs=active_obs[:,None,:]-active_obs[None,:,:]
                    pair_dists=np.linalg.norm(diffs,axis=-1)
                    np.fill_diagonal(pair_dists,np.inf)
                    if np.min(pair_dists)<min_obs_sep:
                        continue
            self.waypoint_active=self.blocked;self._objects_at(0)
            mujoco.mj_forward(self.model,self.data)
            distances=self._distances()
            if not options.get("allow_initial_collision",False) and distances.size and distances.min()<min_robot_clearance:
                if "obstacle_positions" in options:
                    raise ValueError("Explicit obstacles overlap or start too close to the robot")
                continue
            break
        else:
            raise RuntimeError(f"Could not sample a collision-free reset in {max_attempts} attempts")
        self.elapsed_steps=0;self.previous_action=np.zeros(3);self.tcp_velocity=np.zeros(3)
        self.previous_distance=float(np.linalg.norm(self.goal-self.tcp))
        self.precision_paid=False;self.ever_reached=False;self.ever_collision=False
        self.safe_steps=0;self.accurate_steps=0;self._done=False
        return self._observation(),self._info(distances,False)

    def _observation(self):
        tcp=self.tcp;parts=[tcp,self.tcp_velocity,self.goal-tcp,self.goal_velocity,
                            self.waypoint-tcp if self.waypoint_active else np.zeros(3)]
        for i in range(5):
            parts.extend([self.obstacles[i]-tcp,self.obstacle_velocity[i]] if i<self.num_obstacles else [np.zeros(3),np.zeros(3)])
        obs=np.concatenate(parts).astype(np.float32)
        if obs.shape!=(45,) or not np.isfinite(obs).all():
            raise RuntimeError("Invalid observation")
        return obs

    def _info(self, distances, collision):
        distance=float(np.linalg.norm(self.goal-self.tcp))
        return dict(position_error=distance,distance=distance,min_distance=float(distances.min()) if distances.size else None,
                    obstacle_distances=distances.tolist(),collision=bool(collision),reached=bool(self.ever_reached),
                    no_collision=not self.ever_collision,is_success=bool(self.ever_reached and not self.ever_collision),
                    num_obstacles=self.num_obstacles,blocked=self.blocked,waypoint_active=self.waypoint_active,
                    safe_rate=self.safe_steps/max(1,self.elapsed_steps),accuracy=self.accurate_steps/max(1,self.elapsed_steps),
                    control_dt=float(self.dt),physics_time=float(self.data.time),
                    curriculum_stage=self.curriculum_state['stage'],
                    curriculum_max_obstacles=self.curriculum_state['max_obstacles'])

    def step(self, action):
        if self._done:
            raise RuntimeError("Episode ended; call reset(), no internal autoreset is performed")
        action=np.asarray(action,dtype=float)
        if action.shape!=(3,) or not np.isfinite(action).all():
            raise ValueError("Action must be a finite 3D vector")
        action=np.clip(action,-1,1)
        before=self.tcp
        jac=np.zeros((3,self.model.nv))
        mujoco.mj_jacSite(self.model,self.data,jac,None,self.tcp_site)
        j=jac[:,self.dofadr];control=self.config["control"]
        dq=j.T@np.linalg.solve(j@j.T+control["ik_damping"]**2*np.eye(3),control["action_scale"]*action)
        target=self.data.qpos[self.qadr]+dq
        limits=self.model.jnt_range[self.arm_joints];margin=control["joint_limit_margin"]
        target=np.clip(target,limits[:,0]+margin,limits[:,1]-margin)
        self.data.ctrl[self.arm_actuators]=target;self.data.ctrl[self.gripper]=control["gripper_ctrl"]
        collision=False;previous_waypoint_distance=float(np.linalg.norm(self.waypoint-before)) if self.waypoint_active else 0
        for _ in range(self.config["physics"]["n_substeps"]):
            self._objects_at(float(self.data.time+self.model.opt.timestep))
            mujoco.mj_step(self.model,self.data)
            mujoco.mj_forward(self.model,self.data)
            collision=collision or self._native_collision()
            if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all() or any(w.number for w in self.data.warning):
                raise RuntimeError("Physics instability: nonfinite state or MuJoCo warning; not a successful episode")
        self.elapsed_steps+=1
        self.tcp_velocity=(self.tcp-before)/self.dt
        distances=self._distances();distance=float(np.linalg.norm(self.goal-self.tcp))
        self.ever_reached=self.ever_reached or distance<=self.config["task"]["success_tolerance"]
        self.ever_collision=self.ever_collision or collision
        self.safe_steps+=int(not collision)
        self.accurate_steps+=int(not collision and distance<=self.config["task"]["accuracy_tolerance"])
        precision_mode=self.config["reward"].get("precision_bonus_mode","once")
        if precision_mode=="per_step":
            precision_event=(distance<=self.config["reward"]["precision_tolerance"]) and (not collision)
        else:
            precision_event=distance<=self.config["reward"]["precision_tolerance"] and not self.precision_paid
            self.precision_paid=self.precision_paid or precision_event
        truncated=self.elapsed_steps>=self.config["task"]["max_episode_steps"]
        waypoint_progress=0.0
        waypoint_reach_event=False
        goal_distance_multiplier=float(self.config["reward"].get("waypoint_goal_discount",1.0)) if self.waypoint_active else 1.0
        if self.waypoint_active:
            wp_distance=float(np.linalg.norm(self.waypoint-self.tcp))
            waypoint_progress=previous_waypoint_distance-wp_distance
            if wp_distance<=self.config["task"]["waypoint_tolerance"]:
                waypoint_reach_event=not collision
                self.waypoint_active=False
        reward,terms=compute_reward(self.config["reward"],distance=distance,previous_distance=self.previous_distance,
                                   obstacle_distances=distances,collision=collision,action=action,previous_action=self.previous_action,
                                   precision_event=precision_event,truncated=truncated,waypoint_progress=waypoint_progress,
                                   waypoint_reach_event=waypoint_reach_event,goal_distance_multiplier=goal_distance_multiplier)
        self.previous_distance=distance;self.previous_action=action.copy();self._done=truncated
        info=self._info(distances,collision);info.update(reward_terms=terms,reward_scale=self.config["reward"]["scale"],
                                                       precision_event=precision_event,joint_target=target.tolist())
        return self._observation(),reward,False,bool(truncated),info

    def render(self):
        if self.render_mode!="rgb_array":
            raise RuntimeError("Create environment with render_mode='rgb_array'")
        if self._renderer is None:
            self._renderer=mujoco.Renderer(self.model,height=480,width=640)
        self._renderer.update_scene(self.data)
        return self._renderer.render().copy()

    def close(self):
        if self._renderer is not None:
            self._renderer.close();self._renderer=None


def make_env(*, task_config=DEFAULT_CONFIG, assets_dir=None,
             scenario="dynamic_goal_dynamic_obstacles", evaluation=False, render_mode=None):
    if assets_dir is not None and Path(assets_dir).resolve()!=(ROOT/"assets/franka_emika_panda").resolve():
        raise ValueError("This reconstruction uses its pinned project-local official assets")
    return PandaPaperLikeEnv(task_config,scenario=scenario,evaluation=evaluation,render_mode=render_mode)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    parser.add_argument("--scenario",default="dynamic_goal_dynamic_obstacles")
    parser.add_argument("--smoke-test",action="store_true",required=True)
    args=parser.parse_args()
    env=PandaPaperLikeEnv(args.config,scenario=args.scenario)
    try:
        obs,info=env.reset(seed=0)
        for _ in range(5):
            obs,reward,_,_,info=env.step(np.array([0.05,-0.05,0.02],dtype=np.float32))
        print(json.dumps(dict(status="passed",implementation="guide_reconstruction_v1",nq=env.model.nq,nv=env.model.nv,nu=env.model.nu,
                              obs=list(obs.shape),action=list(env.action_space.shape),tcp=env.tcp.tolist(),
                              physics_steps=50,physics_time=env.data.time,task_config=str(args.config.resolve()),
                              config_sha256=file_sha256(args.config),info=info),indent=2))
    finally:
        env.close()


if __name__=="__main__":
    main()
