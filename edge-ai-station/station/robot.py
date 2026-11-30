"""URDF for the Robot Mirror robot, built from the same DIMS the browser uses.

ROS convention (REP-103): x forward, y left, z up. The arms hang straight down at
zero; joint signs match station.pose (pitch>0 forward, roll>0 outward, elbow>0 bends).

    ros2 run robot_state_publisher robot_state_publisher \
        --ros-args -p robot_description:="$(curl -s localhost:8020/robot.urdf)"
"""
from .pose import ARM_JOINTS, DIMS, LIMITS

COL = {"body": "0.15 0.15 0.18 1", "accent": "0.46 0.73 0.0 1", "joint": "0.55 0.2 0.6 1"}


def _link(name, geom="", xyz="0 0 0", color="body"):
    vis = (f'<visual><origin xyz="{xyz}"/><geometry>{geom}</geometry>'
           f'<material name="{color}"><color rgba="{COL[color]}"/></material></visual>') if geom else ""
    return f'<link name="{name}">{vis}</link>'


def _joint(name, parent, child, xyz, axis, lim_key):
    lo, hi = LIMITS[lim_key]
    return (f'<joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{child}"/>'
            f'<origin xyz="{xyz}"/><axis xyz="{axis}"/>'
            f'<limit lower="{lo}" upper="{hi}" effort="10" velocity="3"/></joint>')


def urdf():
    d = DIMS
    th, sw, ua, fa = d["torso_height"], d["shoulder_width"], d["upper_arm"], d["forearm"]
    parts = ['<?xml version="1.0"?>', '<robot name="edge_ai_mirror_bot">',
             _link("base_link", f'<cylinder radius="0.18" length="{d["base_height"]}"/>',
                   f'0 0 {d["base_height"] / 2}'),
             _link("torso", f'<box size="0.2 {sw - 0.08} {th}"/>', f"0 0 {th / 2}"),
             _joint("torso_yaw", "base_link", "torso", f'0 0 {d["base_height"]}', "0 0 1", "torso_yaw"),
             _link("neck"),
             _joint("head_yaw", "torso", "neck", f'0 0 {th + d["neck"]}', "0 0 1", "head_yaw"),
             _link("head", f'<box size="0.18 0.22 {d["head"]}"/>', f'0 0 {d["head"] / 2}', "accent"),
             _joint("head_pitch", "neck", "head", "0 0 0", "0 1 0", "head_pitch")]
    for side, y in (("left", 1), ("right", -1)):
        s = f"{side}_"
        # semantic axes in the body frame, mapped to ROS (x fwd, y left, z up):
        #   pitch about -body_x  -> about -y ; roll about body_z -> about x (+x left arm, -x right)
        #   yaw about +/-body_y  -> about +/-z ; elbow about -body_x -> about -y
        axes = {"shoulder_pitch": "0 -1 0", "shoulder_roll": f"{y} 0 0",
                "shoulder_yaw": f"0 0 {y}", "elbow": "0 -1 0"}
        chain = [("torso", f"0 {y * sw / 2} {th - 0.04}")]
        links = [s + "shoulder_pitch_link", s + "shoulder_roll_link", s + "upper_arm", s + "forearm"]
        for j, child in zip(ARM_JOINTS, links):
            parent, xyz = chain[-1]
            parts.append(_joint(s + j, parent, child, xyz, axes[j], j))
            if child == s + "upper_arm":
                parts.append(_link(child, f'<cylinder radius="0.045" length="{ua}"/>', f"0 0 {-ua / 2}"))
                chain.append((child, f"0 0 {-ua}"))
            elif child == s + "forearm":
                parts.append(_link(child, f'<cylinder radius="0.04" length="{fa}"/>', f"0 0 {-fa / 2}", "accent"))
            else:
                parts.append(_link(child, '<sphere radius="0.06"/>' if j == "shoulder_pitch" else "",
                                   color="joint"))
                chain.append((child, "0 0 0"))
    parts.append("</robot>")
    return "\n".join(parts)
