"""Build the Asimov 1 (25-DOF) standing scene from the upstream asimov-1 model.

The upstream MJCF is left untouched. We load it with MjSpec and add:
  * a ground plane (if the model doesn't already have one),
  * PD position actuators on every joint (the upstream model ships with none,
    which is why it collapses in the viewer),
  * a "stand" keyframe with slightly bent knees.

Run directly to write scene_stand.xml (open it in the MuJoCo viewer).
"""
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent / "asimov-1" / "sim-model" / "asimov_1_25dof"
UPSTREAM_XML = UPSTREAM / "xml" / "asimov_1_25dof.xml"
SCENE_XML = HERE / "scene_stand.xml"

# Joints the policy controls (legs + waist). Everything else (arms, neck)
# is held at its default angle by PD only.
LEG_JOINTS = [
    f"{side}_{j}_joint"
    for side in ("left", "right")
    for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
]
POLICY_JOINTS = LEG_JOINTS + ["waist_yaw_joint"]

# Stand pose: slight crouch. Pitch joints on the right side have mirrored axes,
# so their signs flip. Unlisted joints default to their `ref` angle.
STAND_POSE = {
    "left_hip_pitch_joint": -0.20, "right_hip_pitch_joint": 0.20,
    "left_knee_joint": 0.40, "right_knee_joint": -0.40,
    "left_ankle_pitch_joint": -0.20, "right_ankle_pitch_joint": 0.20,
}

# (kp, kv) per joint-name keyword. Torque limits come from the model's actuatorfrcrange.
GAINS = [
    ("hip_pitch", 150, 5.0), ("hip_roll", 150, 5.0), ("hip_yaw", 80, 3.0),
    ("knee", 200, 6.0), ("ankle_pitch", 100, 4.0), ("ankle_roll", 50, 2.0),
    ("waist", 80, 3.0), ("neck", 15, 0.5),
    ("shoulder", 40, 1.5), ("elbow", 20, 1.0), ("wrist", 10, 0.5),
]


def gains_for(name):
    for key, kp, kv in GAINS:
        if key in name:
            return kp, kv
    raise KeyError(name)


def build_spec():
    spec = mujoco.MjSpec.from_file(str(UPSTREAM_XML))
    spec.meshdir = str(UPSTREAM / "meshes")  # absolute, so the scene works from anywhere

    # Ground plane
    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms):
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                                size=[0, 0, 0.05], friction=[1.0, 0.005, 0.0001])

    # PD position actuators on every hinge joint
    for j in spec.joints:
        if j.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        kp, kv = gains_for(j.name)
        a = spec.add_actuator(name=j.name.replace("_joint", ""), target=j.name,
                              trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=kp, kv=kv)
        lo, hi = j.actfrcrange
        if hi > lo:
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.forcerange = [lo, hi]
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.ctrlrange = j.range
    return spec


def stand_qpos(model, pelvis_z):
    q = model.qpos0.copy()
    q[2] = pelvis_z
    for name, val in STAND_POSE.items():
        q[model.joint(name).qposadr[0]] = val
    return q


def foot_contact_height(model):
    """Pelvis height that puts the lowest foot contact point exactly on the floor."""
    d = mujoco.MjData(model)
    d.qpos[:] = stand_qpos(model, 1.0)
    mujoco.mj_kinematics(model, d)
    feet = [i for i in range(model.ngeom) if "foot" in (model.geom(i).name or "")]
    lowest = min(d.geom_xpos[i][2] - model.geom_size[i][0] for i in feet)
    return 1.0 - lowest


def build_model():
    spec = build_spec()
    model = spec.compile()
    q = stand_qpos(model, foot_contact_height(model) + 0.001)
    ctrl = [q[model.jnt_qposadr[model.actuator_trnid[i, 0]]] for i in range(model.nu)]
    spec.add_key(name="stand", qpos=q.tolist(), ctrl=ctrl)
    return spec, spec.compile()


if __name__ == "__main__":
    spec, model = build_model()
    SCENE_XML.write_text(spec.to_xml())
    print(f"wrote {SCENE_XML.name}: nu={model.nu}, stand pelvis z={model.key('stand').qpos[2]:.3f}")
