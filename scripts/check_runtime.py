import importlib.metadata
import json
import os
import sys
from pathlib import Path

import mujoco
import torch

torch.set_num_threads(1)
assert torch.cuda.is_available(), "CUDA unavailable"
assert torch.__version__ == "2.11.0+cu128"
assert torch.version.cuda == "12.8"
assert mujoco.__version__ == "3.17.0"
assert "sm_120" in torch.cuda.get_arch_list(), "Wheel does not include sm_120"
left = torch.randn(128, 128, device="cuda")
right = torch.randn(128, 128, device="cuda")
product = left @ right
torch.cuda.synchronize()
assert torch.isfinite(product).all().item()
assert torch.allclose(product.cpu(), left.cpu() @ right.cpu(), atol=0.001, rtol=0.001)
maps = Path("/proc/self/maps").read_text().splitlines()
foreign = sorted({line.split()[-1] for line in maps if "/miniconda3/" in line or "/.holosoma_deps/" in line})
assert not foreign, f"Unexpected foreign environment libraries: {foreign}"
assert not any("miniconda3" in path or ".holosoma_deps" in path for path in sys.path)
assert "/panda_sac_project/.python/" in sys.base_prefix
assert os.environ.get("LD_LIBRARY_PATH") is None
result = dict(status="passed", python=sys.version, executable=sys.executable, base_prefix=sys.base_prefix,
              versions={name: importlib.metadata.version(name) for name in
                        ["torch", "mujoco", "numpy", "gymnasium", "PyYAML", "imageio", "imageio-ffmpeg", "pytest"]},
              torch_import_version=torch.__version__, cuda_runtime=torch.version.cuda,
              gpu=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0),
              architectures=torch.cuda.get_arch_list(), actual_cuda_matmul=True,
              mujoco_engine_version=mujoco.mj_versionString(),
              foreign_conda_libraries=foreign, ld_library_path=os.environ.get("LD_LIBRARY_PATH"),
              loaded_cuda_and_simulation_libraries=sorted({line.split()[-1] for line in maps if
                  any(marker in line for marker in ["/torch/lib/", "/nvidia/", "libcuda.so", "libmujoco"])}))
output = Path(sys.argv[1])
output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(json.dumps(result, ensure_ascii=False, indent=2))

