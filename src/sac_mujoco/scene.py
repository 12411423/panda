"""Build a derived scene in memory; never edit official MJCF or mesh assets."""
import xml.etree.ElementTree as ET
from .config import ROOT


def scene_xml(config, *, portable=False):
    tree = ET.parse(ROOT/"assets/franka_emika_panda/panda.xml")
    root = tree.getroot(); root.set("model","panda_guide_reconstruction")
    compiler = root.find("compiler")
    compiler.set("meshdir", "../franka_emika_panda/assets" if portable else str(ROOT/"assets/franka_emika_panda/assets"))
    root.find("option").set("timestep",str(config["physics"]["timestep"]))
    preserve_wrist = bool(config["physics"].get("preserve_wrist_gains", False))
    wrist_joints = {"joint5", "joint6", "joint7"}
    for actuator in root.find("actuator"):
        joint_name = actuator.get("joint", "")
        if joint_name.startswith("joint") and not (preserve_wrist and joint_name in wrist_joints):
            kp, kd = config["physics"]["arm_kp"], config["physics"]["arm_kd"]
            actuator.set("gainprm", str(kp))
            actuator.set("biasprm", f"0 {-kp} {-kd}")
    hand = root.find(".//body[@name='hand']")
    ET.SubElement(hand,"site",name="tcp",pos=" ".join(map(str,config["control"]["tcp_offset"])),size="0.008",rgba="1 0.4 0 1")
    world = root.find("worldbody")
    ET.SubElement(world,"light",pos="0 -1 2",dir="0 0 -1",diffuse="0.8 0.8 0.8")
    ET.SubElement(world,"geom",name="floor",type="plane",pos="0 0 -0.065",size="2 2 0.05",rgba="0.20 0.24 0.30 1")
    ET.SubElement(world,"geom",name="table",type="box",pos=" ".join(map(str,config["task"]["table_center"])),
                  size=" ".join(map(str,config["task"]["table_half_size"])),rgba="0.45 0.38 0.30 1")
    for name,rgba,size in [("goal","0.1 0.9 0.2 0.7",0.018),("waypoint","1 0.8 0 0.6",0.012)]:
        body=ET.SubElement(world,"body",name=name,mocap="true",pos="0.4 0 0.5")
        ET.SubElement(body,"geom",name=name+"_marker",type="sphere",size=str(size),rgba=rgba,contype="0",conaffinity="0")
    for i in range(5):
        body=ET.SubElement(world,"body",name=f"obstacle{i}",mocap="true",pos=f"{5+i} 0 -5")
        ET.SubElement(body,"geom",name=f"obstacle{i}_geom",type="sphere",size=str(config["task"]["obstacle_radius"]),rgba="0.85 0.15 0.18 0.85")
    ET.SubElement(root,"statistic",center="0.35 0 0.35",extent="1.0")
    return ET.tostring(root,encoding="unicode")
