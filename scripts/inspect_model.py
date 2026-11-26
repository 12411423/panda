import json
from panda_sim.validation import load_home, model_structure

model, _ = load_home()
structure = model_structure(model)
print(f"Official Panda: nq={model.nq}, nv={model.nv}, nu={model.nu}, dt={model.opt.timestep}s")
for joint in structure["joints"]:
    unit = "m" if joint["type"] == "mjJNT_SLIDE" else "rad"
    print(f'{joint["name"]}: {joint["type"]}, limit={joint["range"]} {unit}')
print(json.dumps(structure, indent=2))
