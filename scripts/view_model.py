"""Optional short desktop demo of the exact same official actuator program."""
import argparse
import os
import threading
import time

os.environ["MUJOCO_GL"] = "glfw"
os.environ.pop("PYOPENGL_PLATFORM", None)

import mujoco
import mujoco.viewer
from panda_sim.validation import actuator_mapping, command_at, load_home

parser = argparse.ArgumentParser()
parser.add_argument("--seconds", type=float, default=8.0)
args = parser.parse_args()
if not 0 < args.seconds <= 30:
    parser.error("Use a short 0–30 second foundation demo")
model, data = load_home()
mapping, home_ctrl = actuator_mapping(model), data.ctrl.copy()
step = 0
# MuJoCo's passive viewer owns a daemon rendering thread.  Wait for that
# thread's normal teardown after close, rather than exiting Python during it.
threads_before = set(threading.enumerate())
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running() and data.time < args.seconds:
        started = time.perf_counter()
        if step % 10 == 0:
            data.ctrl[:] = command_at(model, home_ctrl, float(data.time), mapping)
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(max(0, model.opt.timestep-(time.perf_counter()-started)))
        step += 1
for thread in set(threading.enumerate()) - threads_before:
    thread.join(timeout=5)
    if thread.is_alive():
        raise RuntimeError(f"Viewer thread did not finish closing: {thread.name}")
print(f"Desktop demo finished: mj_step calls={step}, simulation time={data.time:.3f}s")

