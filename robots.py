"""Multiple robot bodies behind one shared ("canonical") joint convention.

Canonical convention = Asimov 1's joint axes. For each other robot we compute a
per-joint sign (+1/-1) by comparing joint axes in the world frame at the zero
pose, so "+0.3 on left_knee" bends the knee the same way on every robot.

Each robot gets: PD position actuators, named foot contact spheres, a floor,
and a "stand" keyframe built from the SAME canonical stand pose.
"""
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

import scene  # Asimov builder (v1-v3)

HERE = Path(__file__).resolve().parent
G1_DIR = (HERE.parent / "Robot Policy Lab" / "Robot_Assets" / "unitree_lerobot" /
          "unitree_lerobot" / "eval_robot" / "assets" / "g1")
G1_XML = G1_DIR / "g1_body29_hand14.xml"
H1_DIR = HERE.parent / "unitree_mujoco" / "unitree_robots" / "h1"
H1_XML = H1_DIR / "scene.xml"

POLICY_JOINTS = scene.POLICY_JOINTS          # 12 leg joints + waist_yaw (same names on both robots)
CANONICAL_STAND = scene.STAND_POSE           # in Asimov's (canonical) joint convention

# G1 PD gains (kp, kv) by joint-name keyword; first match wins.
G1_GAINS = [
    ("hip_pitch", 100, 2.5), ("hip_roll", 100, 2.5), ("hip_yaw", 100, 2.5),
    ("knee", 150, 4.0), ("ankle_pitch", 40, 2.0), ("ankle_roll", 40, 2.0),
    ("waist", 200, 5.0), ("shoulder", 40, 1.0), ("elbow", 40, 1.0),
    ("wrist", 20, 0.5), ("hand", 2, 0.05),
]


H1_GAINS = [
    ("hip_yaw", 150, 3.0), ("hip_roll", 150, 3.0), ("hip_pitch", 150, 3.0),
    ("knee", 200, 4.0), ("ankle", 40, 2.0), ("torso", 300, 6.0),
    ("shoulder", 100, 2.0), ("elbow", 100, 2.0),
]

# canonical joint -> this robot's joint name (None = robot doesn't have it)
H1_JOINT_MAP = {
    "left_ankle_pitch_joint": "left_ankle_joint", "right_ankle_pitch_joint": "right_ankle_joint",
    "left_ankle_roll_joint": None, "right_ankle_roll_joint": None,
    "waist_yaw_joint": "torso_joint",
}


@dataclass
class Robot:
    name: str
    model: mujoco.MjModel
    sign: np.ndarray                     # canonical -> raw sign per policy joint
    stand_z: float
    nominal: dict = field(default_factory=dict)  # untouched copies for randomization
    joint_map: list = None                # raw joint name per canonical joint (None = missing)
    foot_bodies: tuple = ("left_ankle_roll_link", "right_ankle_roll_link")


def _gains(table, name):
    for key, kp, kv in table:
        if key in name:
            return kp, kv
    raise KeyError(name)


def _add_pd_actuators(spec, table, force_limits=None):
    for a in list(spec.actuators):
        spec.delete(a)
    for j in spec.joints:
        if j.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        kp, kv = _gains(table, j.name)
        a = spec.add_actuator(name=j.name.replace("_joint", ""), target=j.name,
                              trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=kp, kv=kv)
        lo, hi = (force_limits or {}).get(j.name, j.actfrcrange)
        if hi > lo:
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.forcerange = [lo, hi]
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.ctrlrange = j.range


ARM_KEYS = ("shoulder", "elbow", "wrist", "hand")


def build_g1_spec(fast=False):
    """fast=True (training speed-up, ~+78% physics): arm/hand links don't collide and the 14 finger
    joints are welded (they're only ever held still while standing). Same masses; legs, feet, pelvis
    and torso collisions unchanged. Evaluate on the normal "g1"."""
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    spec.meshdir = str(G1_DIR / "meshes")
    if fast:   # finger joints are only ever held still: weld them (fewer DOF to solve)
        for j in list(spec.joints):
            if "hand" in j.name:
                spec.delete(j)
    _add_pd_actuators(spec, G1_GAINS)
    # name the 4 small foot spheres on each ankle_roll_link like Asimov's
    for side in ("left", "right"):
        body = spec.body(f"{side}_ankle_roll_link")
        spheres = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_SPHERE]
        for i, g in enumerate(spheres, 1):
            g.name = f"{side}_foot{i}_collision"
            g.friction = [1.0, 0.005, 0.0001]
    # match Asimov's physics options
    if fast:
        for b in spec.bodies:
            if any(k in b.name for k in ARM_KEYS):
                for g in b.geoms:
                    g.contype, g.conaffinity = 0, 0
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.find_body("floor") if False else None
    for g in spec.worldbody.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.name = "floor"
    return spec


def build_h1_spec():
    spec = mujoco.MjSpec.from_file(str(H1_XML))
    spec.meshdir = str(H1_DIR / "assets")
    force = {}
    for a in spec.actuators:  # H1 keeps torque limits on its motors, not its joints
        if a.target != "not_use_joint":
            force[a.target] = list(a.ctrlrange)
    spec.delete(spec.body("not_use_body"))
    _add_pd_actuators(spec, H1_GAINS, force)
    for side in ("left", "right"):
        body = spec.body(f"{side}_ankle_link")
        for g in body.geoms:          # sole mesh -> visual only; contact via 4 spheres
            g.contype, g.conaffinity = 0, 0
        corners = [(-0.09, 0.012), (-0.09, -0.012), (0.19, 0.012), (0.19, -0.012)]
        for i, (x, y) in enumerate(corners, 1):
            body.add_geom(name=f"{side}_foot{i}_collision", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                          size=[0.005, 0, 0], pos=[x, y, -0.065], friction=[1.0, 0.005, 0.0001],
                          contype=1, conaffinity=1, condim=3, group=3)
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    return spec


def canonical_signs(model, ref_model, jmap):
    """+1 if the joint axis points the same way as in the reference (Asimov) model."""
    def axis(m, j):
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        return d.xaxis[m.joint(j).id].copy()
    out = []
    for j, raw in zip(POLICY_JOINTS, jmap):
        out.append(1.0 if raw is None or np.dot(axis(model, raw), axis(ref_model, j)) > 0 else -1.0)
    return np.array(out)


def stand_qpos(model, sign, z, jmap):
    q = model.qpos0.copy()
    q[2] = z
    for i, (j, raw) in enumerate(zip(POLICY_JOINTS, jmap)):
        if raw is not None:
            q[model.joint(raw).qposadr[0]] = sign[i] * CANONICAL_STAND.get(j, 0.0)
    return q


def foot_height(model, sign, jmap):
    d = mujoco.MjData(model)
    d.qpos[:] = stand_qpos(model, sign, 1.0, jmap)
    mujoco.mj_kinematics(model, d)
    feet = [i for i in range(model.ngeom) if "foot" in (model.geom(i).name or "")]
    return 1.0 - min(d.geom_xpos[i][2] - model.geom_size[i][0] for i in feet)


def _finish(name, spec, ref_model, joint_map=None, foot_bodies=None):
    jmap = [(joint_map or {}).get(j, j) for j in POLICY_JOINTS]
    model = spec.compile()
    sign = canonical_signs(model, ref_model, jmap) if ref_model is not None else np.ones(len(POLICY_JOINTS))
    z = foot_height(model, sign, jmap) + 0.001
    q = stand_qpos(model, sign, z, jmap)
    ctrl = [q[model.jnt_qposadr[model.actuator_trnid[i, 0]]] for i in range(model.nu)]
    for k in list(spec.keys):
        spec.delete(k)
    spec.add_key(name="stand", qpos=q.tolist(), ctrl=ctrl)
    model = spec.compile()
    nominal = dict(body_mass=model.body_mass.copy(), body_inertia=model.body_inertia.copy(),
                   gainprm=model.actuator_gainprm.copy(), biasprm=model.actuator_biasprm.copy(),
                   forcerange=model.actuator_forcerange.copy(), geom_friction=model.geom_friction.copy())
    r = Robot(name, model, sign, z, nominal, jmap)
    if foot_bodies:
        r.foot_bodies = foot_bodies
    return r, spec


def load_robots(names=("asimov", "g1", "h1")):
    asimov_spec, _ = scene.build_model()
    asimov, _ = _finish("asimov", asimov_spec, None)
    out = {"asimov": asimov}
    if "g1" in names:
        out["g1"], _ = _finish("g1", build_g1_spec(), asimov.model)
    if "g1fast" in names:   # same G1, arm/hand collisions off (training speed-up)
        out["g1fast"], _ = _finish("g1fast", build_g1_spec(fast=True), asimov.model)
    if "h1" in names:
        out["h1"], _ = _finish("h1", build_h1_spec(), asimov.model, H1_JOINT_MAP,
                               ("left_ankle_link", "right_ankle_link"))
    return {n: out[n] for n in names}


if __name__ == "__main__":
    robots = load_robots()
    for r in robots.values():
        m = r.model
        mass = m.body_subtreemass[1]
        print(f"{r.name}: nu={m.nu} mass={mass:.1f}kg stand_z={r.stand_z:.3f}")
        print("   map/sign:", {j.replace('_joint', ''): (raw.replace('_joint', '') if raw else None, int(sg))
                                for j, raw, sg in zip(POLICY_JOINTS, r.joint_map, r.sign)})
