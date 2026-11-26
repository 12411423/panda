"""Decode every frame and optionally play the short generated video on X11."""
import argparse
import json
import os
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("video", type=Path)
parser.add_argument("--play", action="store_true")
args = parser.parse_args()
output = args.video.parent/"video_check.json"
if output.exists():
    parser.error(f"Output already exists: {output}; retain the original evidence")
reader = imageio_ffmpeg.read_frames(str(args.video), pix_fmt="rgb24")
metadata = next(reader)
first = middle = None
frames = 0
for raw in reader:
    frame = np.frombuffer(raw, dtype=np.uint8)
    if frames == 0:
        first = frame.copy()
    if frames == 120:
        middle = frame.copy()
    frames += 1
assert frames == 240, f"Expected full 8s/30fps video, got {frames} frames"
assert metadata["size"] == (640,480)
assert metadata["fps"] == 30
difference = float(np.mean(np.abs(first.astype(float)-middle.astype(float))))
assert difference > 0.05
result = dict(status="passed", video=str(args.video.resolve()), decoded_frames=frames,
              metadata=metadata, mean_first_middle_pixel_difference=difference,
              bytes=args.video.stat().st_size, desktop_playback="not_requested")
if args.play:
    command = ["/usr/bin/ffplay", "-loglevel", "error", "-an", "-autoexit", "-window_title", "Panda Phase 1 actuator motion", str(args.video)]
    env = {key:value for key,value in os.environ.items() if key not in ["LD_LIBRARY_PATH","LD_PRELOAD","PYTHONHOME"]}
    process = subprocess.run(command, env=env, capture_output=True, text=True, timeout=20)
    result["playback_command"] = command
    result["playback_returncode"] = process.returncode
    result["playback_stderr"] = process.stderr
    result["desktop_playback"] = "passed" if process.returncode == 0 else "failed"
    if process.returncode != 0:
        result["status"] = "failed"
output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps(result, ensure_ascii=False, indent=2))
raise SystemExit(0 if result["status"] == "passed" else 1)
