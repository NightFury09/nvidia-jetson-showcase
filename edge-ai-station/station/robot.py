"""URDF for the Robot Mirror robot, built from the same DIMS the browser uses.

ROS convention (REP-103): x forward, y left, z up. Arms and legs hang straight down at
zero. Joint signs match station.pose: pitch>0 forward, roll>0 outward, elbow>0 bends
forward, knee>0 bends backward, finger>0 curls into the palm.

    ./run.sh rviz       # robot_state_publisher + RViz on this URDF
"""
from .pose import ARM_JOINTS, DIMS, FINGER_JOINTS, LIMITS

COL = {"body": "0.72 0.74 0.78 1", "accent": "0.46 0.73 0.0 1", "joint": "0.64 0.15 0.56 1",
       "dark": "0.23 0.24 0.27 1"}
FINGER_Y = {"thumb": 0.0, "index": 0.03, "middle": 0.01, "ring": -0.01, "pinky": -0.03}


def _link(name, geom="", xyz="0 0 0", color="body"):
    vis = (f'<visual><origin xyz="{xyz}"/><geometry>{geom}</geometry>'
           f'<material name="{color}"><color rgba="{COL[color]}"/></material></visual>') if geom else ""
    return f'<link name="{name}">{vis}</link>'


def _joint(name, parent, child, xyz, axis, lim_key):
    lo, hi = LIMITS[lim_key]
    return (f'<joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{child}"/>'
            f'<origin xyz="{xyz}"/><axis xyz="{axis}"/>'
            f'<limit lower="{lo}" upper="{hi}" effort="10" velocity="6"/></joint>')


def urdf():
    d = DIMS
    th, sw, ua, fa = d["torso_height"], d["shoulder_width"], d["upper_arm"], d["forearm"]
    bh, hw, tl, sl = d["base_height"], d["hip_width"], d["thigh"], d["shin"]
    parts = ['<?xml version="1.0"?>', '<robot name="edge_ai_mirror_bot">',
             _link("base_link"),                                           # floor, between the feet
             _link("pelvis", f'<box size="0.18 {hw + 0.1} 0.12"/>', "0 0 0", "dark"),
             f'<joint name="pelvis_fixed" type="fixed"><parent link="base_link"/><child link="pelvis"/>'
             f'<origin xyz="0 0 {bh}"/></joint>',
             _link("torso", f'<box size="0.2 {sw - 0.08} {th}"/>', f"0 0 {th / 2}"),
             _joint("torso_yaw", "pelvis", "torso", "0 0 0.06", "0 0 1", "torso_yaw"),
             _link("neck"),
             _joint("head_yaw", "torso", "neck", f'0 0 {th + d["neck"]}', "0 0 1", "head_yaw"),
             _link("head", f'<box size="0.18 0.22 {d["head"]}"/>', f'0 0 {d["head"] / 2}', "accent"),
             _joint("head_pitch", "neck", "head", "0 0 0", "0 1 0", "head_pitch")]
    for side, y in (("left", 1), ("right", -1)):
        s = f"{side}_"
        # ---- arm: pitch about -y, roll about +/-x (outward), yaw about +/-z, elbow about -y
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
        # ---- wrist: roll about the forearm (+/-z), then flex towards the palm (about -/+x)
        parts += [_link(s + "wrist_roll_link", '<sphere radius="0.03"/>', color="joint"),
                  _joint(s + "wrist_roll", s + "forearm", s + "wrist_roll_link", f"0 0 {-fa}", f"0 0 {y}", "wrist_roll"),
                  _link(s + "palm", f'<box size="0.07 0.025 {d["palm"]}"/>', f'0 0 {-d["palm"] / 2 - 0.02}', "dark"),
                  _joint(s + "wrist_pitch", s + "wrist_roll_link", s + "palm", "0 0 0", f"{-y} 0 0", "wrist_pitch")]
        # ---- fingers: one curl joint each, folding into the palm
        for f in FINGER_JOINTS[1:]:
            parts.append(_joint(s + f, s + "palm", f"{s}{f}_link", f'{FINGER_Y[f]} 0 {-d["palm"] - 0.02}', f"{-y} 0 0", f))
            parts.append(_link(f"{s}{f}_link", f'<box size="0.016 0.016 {d["finger"]}"/>',
                               f'0 0 {-d["finger"] / 2}', "dark"))
        # ---- thumb: spread (swings forward, away from the fingers) + curl (across the palm)
        parts += [_joint(s + "thumb_spread", s + "palm", s + "thumb_base", "0.04 0 -0.035", "0 -1 0", "thumb_spread"),
                  _link(s + "thumb_base"),
                  _joint(s + "thumb", s + "thumb_base", s + "thumb_link", "0 0 0", f"{-y} 0 0", "thumb"),
                  _link(s + "thumb_link", f'<box size="0.018 0.018 {d["finger"] * 0.9}"/>',
                        f'0 0 {-d["finger"] * 0.45}', "dark")]
        # ---- leg: hip pitch about -y, hip roll about +/-x, knee about +y (bends backward)
        laxes = {"hip_pitch": "0 -1 0", "hip_roll": f"{y} 0 0", "knee": "0 1 0"}
        parts += [_joint(s + "hip_pitch", "pelvis", s + "hip_pitch_link", f"0 {y * hw / 2} 0", laxes["hip_pitch"], "hip_pitch"),
                  _link(s + "hip_pitch_link", '<sphere radius="0.06"/>', color="joint"),
                  _joint(s + "hip_roll", s + "hip_pitch_link", s + "thigh", "0 0 0", laxes["hip_roll"], "hip_roll"),
                  _link(s + "thigh", f'<cylinder radius="0.06" length="{tl}"/>', f"0 0 {-tl / 2}"),
                  _joint(s + "knee", s + "thigh", s + "shin", f"0 0 {-tl}", laxes["knee"], "knee"),
                  _link(s + "shin", f'<cylinder radius="0.05" length="{sl}"/>', f"0 0 {-sl / 2}", "accent"),
                  _link(s + "foot", f'<box size="{d["foot"]} 0.09 0.05"/>', f'{d["foot"] / 2 - 0.05} 0 0', "dark"),
                  f'<joint name="{s}ankle_fixed" type="fixed"><parent link="{s}shin"/><child link="{s}foot"/>'
                  f'<origin xyz="0 0 {-sl - 0.035}"/></joint>']
    parts.append("</robot>")
    return "\n".join(parts)
