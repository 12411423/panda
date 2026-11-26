import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser(description="Official Panda actuator motion with actual mj_step integration")
parser.add_argument("--backend", choices=["glfw", "egl"], required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1]/"configs/motion_check.yaml")
args = parser.parse_args()
os.environ["MUJOCO_GL"] = args.backend
if args.backend == "egl":
    os.environ.pop("DISPLAY", None)
    os.environ.pop("WAYLAND_DISPLAY", None)
    os.environ["PYOPENGL_PLATFORM"] = "egl"
else:
    os.environ.pop("PYOPENGL_PLATFORM", None)

# Backend must be chosen before importing mujoco or any OpenGL module.
import yaml
from panda_sim.validation import simulate

result = simulate(yaml.safe_load(args.config.read_text()), args.output, args.backend)
print(json.dumps({key: result[key] for key in ["status", "backend", "metrics", "checks"]}, indent=2))
raise SystemExit(0 if result["status"] == "passed" else 1)
