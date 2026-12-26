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
        if j.range[1] > j.range[0]:                  # (joints without a range: unlimited target)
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


# ---- unseen robots (hold-out test only: never used in training) -------------------------------
UNITREE_DIR = HERE.parent / "unitree_mujoco" / "unitree_robots"
HOLDOUT = {   # name: (scene file, foot body, waist-yaw joint, gains table)
    "h1_2": ("h1_2/scene.xml", "ankle_roll_link", "torso_joint", "heavy"),
    "h2": ("h2/scene.xml", "ankle_pitch_link", "waist_yaw_joint", "heavy"),
    "r1": ("r1/scene.xml", "ankle_roll_link", "waist_yaw_joint", "light"),
}
HOLDOUT_GAINS = {   # by joint keyword, first match wins (H1-like for the big robots, G1-like for R1)
    "heavy": [("hip", 150, 3.0), ("knee", 200, 4.0), ("ankle", 40, 2.0), ("torso", 300, 6.0), ("waist", 300, 6.0),
              ("head", 20, 0.5), ("shoulder", 100, 2.0), ("elbow", 100, 2.0), ("wrist", 20, 0.5), ("", 20, 0.5)],
    "light": [("hip", 100, 2.5), ("knee", 150, 4.0), ("ankle", 40, 2.0), ("waist", 200, 5.0), ("head", 10, 0.3),
              ("shoulder", 40, 1.0), ("elbow", 40, 1.0), ("wrist", 20, 0.5), ("", 10, 0.3)],
}


def holdout_joint_map(name):
    waist = HOLDOUT[name][2]
    return {"waist_yaw_joint": waist} if waist != "waist_yaw_joint" else None


def build_holdout_spec(name):
    """Unseen humanoid from unitree_mujoco, wired like G1/H1: PD position actuators (torque limits from its
    own motors), 4 named foot contact spheres per foot, same physics options."""
    path, foot, _, gains = HOLDOUT[name]
    spec = mujoco.MjSpec.from_file(str(UNITREE_DIR / path))
    force = {a.target: list(a.ctrlrange) for a in spec.actuators}      # its motors' torque limits
    _add_pd_actuators(spec, HOLDOUT_GAINS[gains], force)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    for side in ("left", "right"):
        body = spec.body(f"{side}_{foot}")
        spheres = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_SPHERE and g.contype]
        if len(spheres) >= 4:                    # use its own sole spheres: the 4 outermost corners
            xs = [g.pos[0] for g in spheres]
            back = sorted([g for g in spheres if g.pos[0] <= min(xs) + 1e-6], key=lambda g: g.pos[1])
            front = sorted([g for g in spheres if g.pos[0] >= max(xs) - 1e-6], key=lambda g: g.pos[1])
            corners = [back[-1], back[0], front[-1], front[0]]
        else:                                    # mesh sole: contact via 4 spheres at its bounding box corners
            bid = model.body(f"{side}_{foot}").id
            gid = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid and model.geom_contype[g]][0]
            mid = model.geom_dataid[gid]                 # sole extent from the mesh vertices, in the body frame
            v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, model.geom_quat[gid])
            v = v @ rot.reshape(3, 3).T + model.geom_pos[gid]
            c = (v.min(0) + v.max(0)) / 2
            h = (v.max(0) - v.min(0)) / 2
            for g in body.geoms:
                g.contype, g.conaffinity = 0, 0
            corners = []
            for i, (sx, sy) in enumerate([(-1, 1), (-1, -1), (1, 1), (1, -1)], 1):
                corners.append(body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0],
                                             pos=[c[0] + sx * 0.9 * h[0], c[1] + sy * 0.8 * h[1], c[2] - h[2] + 0.005],
                                             contype=1, conaffinity=1, condim=3, group=3))
        for i, g in enumerate(corners, 1):
            g.name = f"{side}_foot{i}_collision"
            g.friction = [1.0, 0.005, 0.0001]
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    return spec



# ---- extra TRAINING humanoids from MuJoCo Menagerie (robot files only; ../mujoco_menagerie) -------------
# These join training. They are NOT the hold-out robots (H1-2, H2, R1 stay unseen).
MENAGERIE_DIR = HERE.parent / "mujoco_menagerie"
_L, _R = "left", "right"


def _legs(fmt, names, waist=None):
    """canonical joint -> raw name, from a format with {s} (side) and the 6 leg joint names in canonical order
    (hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll)."""
    out = {}
    for side, tag in fmt.items():
        for canon, raw in zip(("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"), names):
            out[f"{side}_{canon}_joint"] = raw.format(s=tag)
    out["waist_yaw_joint"] = waist
    return out


EXTRA = {   # name: (scene file, joint map, foot bodies (left, right))
    "t1": ("booster_t1/scene.xml",
           _legs({_L: "Left", _R: "Right"}, ["{s}_Hip_Pitch", "{s}_Hip_Roll", "{s}_Hip_Yaw", "{s}_Knee_Pitch",
                                             "{s}_Ankle_Pitch", "{s}_Ankle_Roll"], "Waist"),
           ("left_foot_link", "right_foot_link")),
    "n1": ("fourier_n1/scene.xml",
           _legs({_L: "left", _R: "right"}, ["{s}_hip_pitch_joint", "{s}_hip_roll_joint", "{s}_hip_yaw_joint",
                                             "{s}_knee_pitch_joint", "{s}_ankle_pitch_joint", "{s}_ankle_roll_joint"],
                 "waist_yaw_joint"),
           ("left_foot_pitch_link", "right_foot_pitch_link")),
    "adam_lite": ("pndbotics_adam_lite/scene.xml",
                  _legs({_L: "Left", _R: "Right"}, ["hipPitch_{s}", "hipRoll_{s}", "hipYaw_{s}", "kneePitch_{s}",
                                                    "anklePitch_{s}", "ankleRoll_{s}"], "waistYaw"),
                  ("toeLeft", "toeRight")),
    "apollo": ("apptronik_apollo/scene.xml",
               _legs({_L: "l", _R: "r"}, ["{s}_hip_fe", "{s}_hip_aa", "{s}_hip_ie", "{s}_knee_fe", "{s}_ankle_pd",
                                          "{s}_ankle_ie"], "torso_yaw"),
               ("l_foot_link", "r_foot_link")),
    "berkeley": ("berkeley_humanoid/scene.xml",
                 _legs({_L: "LL", _R: "LR"}, ["{s}_HFE", "{s}_HAA", "{s}_HR", "{s}_KFE", "{s}_FFE", "{s}_FAA"], None),
                 ("ll_faa", "lr_faa")),
    "op3": ("robotis_op3/scene.xml",
            _legs({_L: "l", _R: "r"}, ["{s}_hip_pitch", "{s}_hip_roll", "{s}_hip_yaw", "{s}_knee", "{s}_ank_pitch",
                                       "{s}_ank_roll"], None),
            ("l_ank_roll_link", "r_ank_roll_link")),
    # §5.99 tests only, never trained on: one big (94 kg) and one small (3.5 kg)
    "talos": ("pal_talos/scene_position.xml",
              _legs({_L: "left", _R: "right"}, ["leg_{s}_3_joint", "leg_{s}_2_joint", "leg_{s}_1_joint", "leg_{s}_4_joint",
                                                "leg_{s}_5_joint", "leg_{s}_6_joint"], "torso_1_joint"),
              ("leg_left_6_link", "leg_right_6_link")),
    "toddlerbot": ("toddlerbot_2xc/scene.xml",
                   _legs({_L: "left", _R: "right"}, ["{s}_hip_pitch", "{s}_hip_roll", "{s}_hip_yaw_driven", "{s}_knee",
                                                     "{s}_ankle_pitch", "{s}_ankle_roll"], "waist_yaw"),
                   ("left_ankle_roll_link", "right_ankle_roll_link")),
}
# Split of the Menagerie robots (2026-12-04): these three are UNSEEN test robots, like H1-2 / H2 / R1 -- never trained on.
UNSEEN_EXTRA = ("t1", "adam_lite", "op3", "talos", "toddlerbot")
UNSEEN = tuple(HOLDOUT) + UNSEEN_EXTRA
# §5.72: by the user's decision (2026-12-16) some unseen robots may be trained on; name them in the environment
# variable OMNI_TRAIN_ON (comma-separated), e.g. OMNI_TRAIN_ON=h1_2,h2,adam_lite. Everything else stays unseen.
import os as _os
UNSEEN = tuple(r for r in UNSEEN if r not in _os.environ.get("OMNI_TRAIN_ON", "").split(","))
TRAIN_EXTRA = tuple(n for n in EXTRA if n not in UNSEEN_EXTRA)      # n1, apollo, berkeley
G1_MASS = 35.0     # PD gains of the extras = G1's gains x (robot mass / G1 mass)


def _own_torque_limits(spec):
    """Each joint's motor torque limit from the robot's own actuators (motor: ctrlrange; servo: forcerange)."""
    out = {}
    for a in spec.actuators:
        if a.biastype == mujoco.mjtBias.mjBIAS_NONE and a.gaintype == mujoco.mjtGain.mjGAIN_FIXED:
            lo, hi = a.ctrlrange
        else:
            lo, hi = a.forcerange
        if hi > lo:
            out[a.target] = [lo, hi]
    return out


def _sole_spheres(spec, model, body_name, side):
    """Replace a foot's collision geoms by 4 small spheres at the corners of their sole. The sole is found in the
    WORLD frame at the zero pose (feet flat there), so it works whatever way the foot's own frame points."""
    bid = model.body(body_name).id
    mine = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid]
    use = ([g for g in mine if model.geom_contype[g] or model.geom_conaffinity[g]]          # its collision geoms,
           or [g for g in mine if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH] or mine)  # else primitives, else all
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    pts = []
    for g in use:
        c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        R = data.geom_xmat[g].reshape(3, 3)
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pts.append(data.geom_xpos[g] + R @ (c + h * [sx, sy, sz]))
    pts = np.array(pts)
    lo, hi = pts.min(0), pts.max(0)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    Rb, xb = data.xmat[bid].reshape(3, 3), data.xpos[bid]
    body = spec.body(body_name)
    for g in body.geoms:
        g.contype, g.conaffinity = 0, 0
    for i, (sx, sy) in enumerate([(-1, 1), (-1, -1), (1, 1), (1, -1)], 1):
        w = np.array([c[0] + sx * 0.9 * h[0], c[1] + sy * 0.8 * h[1], lo[2] + 0.005])   # world point on the sole
        body.add_geom(name=f"{side}_foot{i}_collision", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0],
                      pos=(Rb.T @ (w - xb)).tolist(),
                      contype=1, conaffinity=1, condim=3, group=3, friction=[1.0, 0.005, 0.0001])


def build_extra_spec(name):
    """Menagerie humanoid wired like the others: PD position actuators (G1 gains scaled by mass; torque limits
    from its own motors), 4 foot contact spheres per foot, same physics options."""
    path, jmap, feet = EXTRA[name]
    spec = mujoco.MjSpec.from_file(str(MENAGERIE_DIR / path))
    force = _own_torque_limits(spec)
    model = spec.compile()
    f = model.body_subtreemass[1] / G1_MASS
    role = {raw: canon for canon, raw in jmap.items() if raw}
    table = []
    for j in spec.joints:
        if j.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        canon = role.get(j.name, "")
        key = next((k for k, _, _ in G1_GAINS if k in canon), None) if canon else None
        kp, kv = _gains(G1_GAINS, key) if key else (40, 1.0)
        table.append((j.name, kp * f, kv * f))
    for a in list(spec.actuators):
        spec.delete(a)
    for jname, kp, kv in table:
        j = spec.joint(jname)
        a = spec.add_actuator(name=jname.replace("_joint", ""), target=jname, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=kp, kv=kv)
        lo, hi = force.get(jname, j.actfrcrange)
        if hi > lo:
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.forcerange = [lo, hi]
        if j.range[1] > j.range[0]:
            a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.ctrlrange = j.range
    for side, body in zip(("left", "right"), feet):
        _sole_spheres(spec, model, body, side)
    floor = spec.geom("floor")
    floor.contype, floor.conaffinity = 1, 1
    for p in list(spec.pairs):
        if "floor" in (p.geomname1, p.geomname2):
            spec.delete(p)
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    return spec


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
    for n in names:
        if n in EXTRA:
            _, jm, feet = EXTRA[n]
            out[n], _ = _finish(n, build_extra_spec(n), asimov.model, jm, feet)
        if n in HOLDOUT:
            foot = HOLDOUT[n][1]
            out[n], _ = _finish(n, build_holdout_spec(n), asimov.model, holdout_joint_map(n),
                                (f"left_{foot}", f"right_{foot}"))
    return {n: out[n] for n in names}


if __name__ == "__main__":
    robots = load_robots()
    for r in robots.values():
        m = r.model
        mass = m.body_subtreemass[1]
        print(f"{r.name}: nu={m.nu} mass={mass:.1f}kg stand_z={r.stand_z:.3f}")
        print("   map/sign:", {j.replace('_joint', ''): (raw.replace('_joint', '') if raw else None, int(sg))
                                for j, raw, sg in zip(POLICY_JOINTS, r.joint_map, r.sign)})


# ---- body variants (training-time body diversity; H1-2 / H2 / R1 are never used) ----------------
# Ranges fixed in advance (broad, not fitted to the hold-out robots):
VARIANT_RANGES = dict(
    scale=(0.85, 1.2),      # uniform size (lengths); mass grows with scale^3
    mass=(0.75, 1.35),      # extra total-mass factor on top of scale^3
    upper=(1.0, 1.5),       # extra factor on upper-body masses (torso/arms/head: higher, heavier top)
    kp=(0.6, 1.4),          # motor stiffness vs. a size-matched robot (PD kp; kd follows)
    torque=(0.6, 1.5),      # motor torque limits vs. a size-matched robot
)
# "size-matched": a bigger/heavier robot gets proportionally stronger, stiffer motors (gravity torque ~ mass x size),
# so kp and torque limits are first multiplied by (mass ratio x scale), then by the random factors above.
# per_joint=True adds an independent factor per motor on top (some motors much weaker/stronger than the rest,
# e.g. a small ankle-roll motor on a heavy robot):
JOINT_RANGES = dict(kp=(0.6, 1.4), torque=(0.25, 1.3))
LEG_KEYS = ("hip", "knee", "ankle", "foot")


def base_spec(name):
    if name == "asimov":
        return scene.build_spec(), None, None
    if name in ("g1", "g1fast"):
        return build_g1_spec(fast=(name == "g1fast")), None, None
    if name == "h1":
        return build_h1_spec(), H1_JOINT_MAP, ("left_ankle_link", "right_ankle_link")
    if name in UNSEEN:
        raise KeyError(f"{name} is an unseen test robot: never used to build training bodies")
    if name in EXTRA:
        return build_extra_spec(name), EXTRA[name][1], EXTRA[name][2]
    raise KeyError(name)


def _scale_spec(spec, s, f, u):
    """Uniformly scale the robot's size by s; masses by s^3*f (upper body *u), inertias accordingly."""
    for m in spec.meshes:
        m.scale = [x * s for x in m.scale]
    for b in spec.bodies:
        if b.name == "world":
            continue
        b.pos = [x * s for x in b.pos]
        b.ipos = [x * s for x in b.ipos]
        low = b.name.lower()
        k = s ** 3 * f * (1.0 if (any(t in low for t in LEG_KEYS) or low == "pelvis") else u)
        b.mass = b.mass * k
        b.inertia = [x * k * s * s for x in b.inertia]
        if not np.any(np.isnan(b.fullinertia)):
            b.fullinertia = [x * k * s * s for x in b.fullinertia]
        for g in b.geoms:
            g.pos = [x * s for x in g.pos]
            if g.type != mujoco.mjtGeom.mjGEOM_MESH:
                g.size = [x * s for x in g.size]
            if not np.any(np.isnan(g.fromto)):
                g.fromto = [x * s for x in g.fromto]
        for j in b.joints:
            j.pos = [x * s for x in j.pos]
        for st in b.sites:
            st.pos = [x * s for x in st.pos]
            st.size = [x * s for x in st.size]


def make_variant(base, s=1.0, f=1.0, u=1.0, kp=1.0, torque=1.0, ref_model=None, rng=None):
    """A bigger/smaller, heavier/lighter, stronger/weaker copy of a training robot (returns a Robot)."""
    spec, jmap, feet = base_spec(base)
    m0 = sum(b.mass for b in spec.bodies)
    _scale_spec(spec, s, f, u)
    mr = sum(b.mass for b in spec.bodies) / m0               # total mass ratio
    k_kp, k_tq = kp * mr * s, torque * mr * s
    for a in spec.actuators:
        jk = rng.uniform(*JOINT_RANGES["kp"]) if rng is not None else 1.0
        jt = rng.uniform(*JOINT_RANGES["torque"]) if rng is not None else 1.0
        a.gainprm[0] = a.gainprm[0] * k_kp * jk
        a.biasprm[1] = a.biasprm[1] * k_kp * jk
        a.biasprm[2] = a.biasprm[2] * np.sqrt(k_kp * jk * mr) * s
        if a.forcerange[1] > a.forcerange[0]:
            a.forcerange = [x * k_tq * jt for x in a.forcerange]
    if ref_model is None:
        asimov_spec, _ = scene.build_model()
        ref_model = _finish("asimov", asimov_spec, None)[0].model
    r, _ = _finish(f"{base}~", spec, ref_model if base != "asimov" else None, jmap, feet)
    r.variant = dict(base=base, scale=s, mass=f, upper=u, kp=kp, torque=torque)
    return r


def sample_variants(base, n, seed=0, ranges=VARIANT_RANGES, per_joint=False):
    rng = np.random.default_rng(seed)
    asimov_spec, _ = scene.build_model()
    ref = _finish("asimov", asimov_spec, None)[0].model
    out = []
    for _ in range(n):
        p = {k: rng.uniform(*ranges[k]) for k in ("scale", "mass", "upper", "kp", "torque")}
        out.append(make_variant(base, p["scale"], p["mass"], p["upper"], p["kp"], p["torque"], ref,
                                rng if per_joint else None))
    return out


# ---- extreme body randomization (round 3; idea from URMAv2 / LocoFormer, our own code) ----------------
# One difficulty d in [0, 1] per body: d = 0 is the robot as built, d = 1 the widest ranges below.
# A performance-based curriculum (ppo_direct.py) raises the largest d the bodies are drawn from.
# Ranges are generic (not fitted to H1-2 / H2 / R1).
EXTREME = dict(
    scale=0.30,        # size x (1 +- 0.30 d)
    mass=0.40,         # extra mass x (1 +- 0.40 d)
    upper=(0.6, 2.5),  # upper-body mass factor: 1 -> [0.6, 2.5] at d = 1 (light or very heavy top)
    kp=0.45,           # all motors' stiffness x (1 +- 0.45 d)
    torque=0.45,       # all motors' torque limit x (1 +- 0.45 d)
    joint_kp=0.4,      # per-motor stiffness x (1 +- 0.4 d)
    joint_torque=(0.75, 0.3),  # per-motor torque x [1 - 0.75 d, 1 + 0.3 d] (some motors much weaker)
    soft_other=0.6,    # joints the policy doesn't drive (waist roll/pitch, arms): stiffness x [1 - 0.6 d, 1 + 0.3 d]
    segment=0.25,      # thigh and shin length x (1 +- 0.25 d), same on both legs
    foot=0.30,         # sole length / width x (1 +- 0.30 d)
    axis_deg=8.0,      # each leg joint axis tilted by up to 8 d degrees in a random direction
)


def _body_of_joint(spec, jname):
    for b in spec.bodies:
        if any(j.name == jname for j in b.joints):
            return b
    return None


def _strip_visual(spec):
    """Training-only copy: freeze every body's mass and inertia as compiled, then drop display-only mesh geoms
    (no collisions) and the meshes nobody uses any more. Physics is unchanged; files get ~100x smaller."""
    m = spec.compile()
    for b in spec.bodies:
        if b.name == "world":
            continue
        i = m.body(b.name).id
        b.explicitinertial = True
        b.mass, b.ipos, b.iquat = float(m.body_mass[i]), m.body_ipos[i].tolist(), m.body_iquat[i].tolist()
        b.inertia = m.body_inertia[i].tolist()
        b.fullinertia = [np.nan] * 6
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.contype == 0 and g.conaffinity == 0:
            spec.delete(g)
    used = {g.meshname for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH}
    for me in list(spec.meshes):
        if me.name not in used:
            spec.delete(me)


def make_extreme_variant(base, d, rng, ref_model=None, strip_visual=False):
    """A randomly varied copy of a training robot at difficulty d (returns a Robot with .variant)."""
    E = EXTREME
    pm = lambda w: 1.0 + rng.uniform(-w, w) * d
    spec, jmap, feet = base_spec(base)
    jm = [(jmap or {}).get(j, j) for j in POLICY_JOINTS]
    policy_joints = {j for j in jm if j}
    s, f = pm(E["scale"]), pm(E["mass"])
    lo, hi = E["upper"]
    u = 1.0 + d * (rng.uniform(lo, hi) - 1.0)
    m0 = sum(b.mass for b in spec.bodies)
    _scale_spec(spec, s, f, u)
    # thigh / shin lengths: the knee body sits at the end of the thigh, the ankle body at the end of the shin
    for canon, w in (("knee", pm(E["segment"])), ("ankle_pitch", pm(E["segment"]))):
        for side in ("left", "right"):
            raw = jm[POLICY_JOINTS.index(f"{side}_{canon}_joint")]
            b = _body_of_joint(spec, raw) if raw else None
            if b is not None:
                b.pos = [x * w for x in b.pos]
    # foot size: spread the 4 sole spheres around their centre (one factor: they stay in the sole plane
    # whatever way the foot's own frame points)
    ff = pm(E["foot"])
    by_name = {g.name: g for g in spec.geoms}
    for side in ("left", "right"):
        gs = [by_name[f"{side}_foot{i}_collision"] for i in range(1, 5)]
        c = np.mean([np.array(g.pos) for g in gs], axis=0)
        for g in gs:
            g.pos = (c + (np.array(g.pos) - c) * ff).tolist()
    # joint axis tilt (leg joints only; small enough that the canonical sign stays the same)
    for jname in policy_joints:
        if "waist" in jname.lower() or "torso" in jname.lower():
            continue
        j = spec.joint(jname)
        a = np.array(j.axis, float)
        a /= np.linalg.norm(a)
        perp = np.cross(a, rng.normal(size=3))
        perp /= np.linalg.norm(perp) + 1e-9
        ang = np.radians(E["axis_deg"] * d * rng.uniform(0, 1))
        j.axis = (np.cos(ang) * a + np.sin(ang) * perp).tolist()
    # motors: size-matched (as make_variant), then global and per-motor factors
    mr = sum(b.mass for b in spec.bodies) / m0
    kp_all, tq_all = pm(E["kp"]), pm(E["torque"])
    lo_t, hi_t = E["joint_torque"]
    for a in spec.actuators:
        if a.target in policy_joints:
            jk = pm(E["joint_kp"])
            jt = 1.0 + d * rng.uniform(-lo_t, hi_t)
        else:
            jk = 1.0 + d * rng.uniform(-E["soft_other"], 0.3)
            jt = 1.0
        k_kp = kp_all * mr * s * jk
        a.gainprm[0] = a.gainprm[0] * k_kp
        a.biasprm[1] = a.biasprm[1] * k_kp
        a.biasprm[2] = a.biasprm[2] * np.sqrt(k_kp * mr) * s
        if a.forcerange[1] > a.forcerange[0]:
            a.forcerange = [x * tq_all * mr * s * jt for x in a.forcerange]
    if strip_visual:
        _strip_visual(spec)
    if ref_model is None:
        asimov_spec, _ = scene.build_model()
        ref_model = _finish("asimov", asimov_spec, None)[0].model
    r, _ = _finish(f"{base}~", spec, ref_model if base != "asimov" else None, jmap, feet)
    r.variant = dict(base=base, d=d, scale=s, mass=f, upper=u, kp=kp_all, torque=tq_all, foot=ff)
    return r


# ---- Google DeepMind MuJoCo Playground motor setup for Apollo (§5.53) ---------------------------------------
# From mujoco_playground/_src/locomotion/apollo/xmls/apollo_mjx_feetonly.xml (Apache-2.0; values only): PD gains
# (kp, kv) by joint keyword, and NO passive joint damping (Menagerie's file has 92-200 N m s/rad on hips/torso,
# which caps e.g. hip_ie at ~0.7 rad/s with its 120 N m motor). Armature and friction loss are the same in both.
PLAYGROUND_GAINS = {"apollo": (("torso", 200, 20), ("neck", 20, 5), ("shoulder", 50, 5), ("elbow", 20, 2),
                               ("wrist", 20, 2), ("hip", 200, 20), ("knee", 200, 20), ("ankle", 50, 5))}
_NOMINAL = {}


def apply_playground_motors(model, base, orig):
    """Set this body's PD gains to Playground's, keeping its own random variation (body gain / nominal gain), and
    zero its passive joint damping. `orig` = (gainprm, biasprm) of the body as loaded, so this is idempotent."""
    if base not in _NOMINAL:
        _NOMINAL[base] = build_extra_spec(base).compile()
    nom = _NOMINAL[base]
    for a in range(model.nu):
        name = model.actuator(a).name
        kp, kv = next(((p, v) for k, p, v in PLAYGROUND_GAINS[base] if k in name), (None, None))
        if kp is None:
            continue
        n = nom.actuator(name).id
        r_kp = orig[0][a, 0] / nom.actuator_gainprm[n, 0]
        r_kv = orig[1][a, 2] / nom.actuator_biasprm[n, 2]
        model.actuator_gainprm[a, 0] = kp * r_kp
        model.actuator_biasprm[a, 1] = -kp * r_kp
        model.actuator_biasprm[a, 2] = -kv * r_kv
    model.dof_damping[6:] = 0.0
