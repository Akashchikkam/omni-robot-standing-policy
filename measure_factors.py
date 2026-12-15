"""Measure every body factor of the 11 robots in physical units (§5.67): kg, cm, Nm/rad, Nm, Nm*s/rad, degrees.
These set the ranges of the fine-step generated bodies (proc_bodies_fine.py): each factor's range = min .. max over
the robots, widened on both sides.
    .venv/bin/python measure_factors.py          -> measure_factors.json + a table
"""
import json
import sys

import mujoco
import numpy as np

sys.path.insert(0, ".")
import measure_segments as ms
import scene
from stand_env import AsimovStandEnv

ROBOTS = ("asimov", "g1fast", "h1", "n1", "apollo", "r1", "t1", "op3", "adam_lite", "h1_2", "h2")
JOINTS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")


def measure(robot):
    e = AsimovStandEnv(robot=robot, push_prob=0.0, init_noise=0.0)
    m = e.model
    jm = e._jmap or list(scene.POLICY_JOINTS)
    seg = ms.measure_model(m, dict(joint_map=jm, sign=list(e.sign), stand_z=e.pelvis_z0), robot)
    d = mujoco.MjData(m)
    d.qpos[:] = m.key_qpos[e.key.id]
    mujoco.mj_forward(m, d)
    M, L = float(m.body_subtreemass[1]), float(seg["leg_len_m"])
    cm = lambda x: 100.0 * float(x)
    kg = lambda pct: M * float(pct) / 100.0
    out = dict(robot=robot, total_mass=M, leg_len=cm(L), thigh_len=cm(seg["thigh_L"] * L),
               shin_len=cm(seg["shin_L"] * L), ankle_h=cm(seg["ankle_L"] * L), foot_len=cm(seg["foot_len_L"] * L),
               foot_w=cm(seg["foot_w_L"] * L), hip_w=cm(seg["hip_w_L"] * L),
               thigh_mass=kg(seg["thigh"]), shin_mass=kg(seg["shin"]), foot_mass=kg(seg["foot"]),
               arm_mass=kg(seg["arms"]) / 2, head_mass=kg(seg["head"]), pelvis_mass=float(m.body_mass[1]))
    out["torso_mass"] = max(M - out["pelvis_mass"] - 2 * (out["thigh_mass"] + out["shin_mass"] + out["foot_mass"])
                            - 2 * out["arm_mass"] - out["head_mass"], 0.0)
    # upper body: bodies not in either leg
    legs = set()
    for o in (0, 6):
        hb = m.jnt_bodyid[m.joint(jm[o]).id]
        ob = m.jnt_bodyid[m.joint(jm[6 - o]).id]
        legs |= set(ms.subtree(m, ms.leg_root(m, hb, ob)))
    upper = [b for b in range(1, m.nbody) if b not in legs]
    name = lambda b: (m.body(b).name or "").lower()
    hip_z = float(np.mean([d.xanchor[m.joint(jm[o]).id][2] for o in (0, 6)]))
    top = max(d.geom_xpos[g][2] + m.geom_rbound[g] * 0.5 for g in range(m.ngeom) if m.geom_bodyid[g] in upper)
    out["height"] = cm(top)
    arm = [b for b in upper if any(w in name(b) for w in ms.ARM_WORDS)]
    left = [b for b in arm if d.xpos[b][1] > d.xpos[1][1]]
    if left:
        root = [b for b in left if m.body_parentid[b] not in left]
        sh = min(root, key=lambda b: abs(d.xpos[b][2] - max(d.xpos[r][2] for r in root)))
        sh_p = d.xpos[sh]
        right = [b for b in arm if d.xpos[b][1] < d.xpos[1][1]]
        rroot = [b for b in right if m.body_parentid[b] not in right]
        out["shoulder_w"] = cm(abs(sh_p[1] - d.xpos[rroot[0]][1])) if rroot else np.nan
        out["torso_len"] = cm(sh_p[2] - hip_z)
        pts = [d.xpos[b] for b in left]
        far = max(np.linalg.norm(p - sh_p) for p in pts)
        elbow = [b for b in left if any(w in name(b) for w in ("elbow", "forearm", "lower"))]
        ua = np.linalg.norm(d.xpos[elbow[0]] - sh_p) if elbow else far / 2
        out["upper_arm_len"], out["forearm_len"] = cm(ua), cm(max(far - ua, 0.0))
        out["head_len"] = cm(top - sh_p[2])
    else:
        for k in ("shoulder_w", "torso_len", "upper_arm_len", "forearm_len", "head_len"):
            out[k] = np.nan
    ub = [b for b in upper]
    um = sum(m.body_mass[b] for b in ub)
    c = sum(m.body_mass[b] * d.xipos[b] for b in ub) / max(um, 1e-9)
    hip_x = float(np.mean([d.xanchor[m.joint(jm[o]).id][0] for o in (0, 6)]))
    out["upper_com_fwd"], out["upper_com_h"] = cm(c[0] - hip_x), cm(c[2] - hip_z)
    # motors (body units, for proportional sampling) + damping, friction, joint ranges of the leg joints
    for k in ("hip_tau", "knee_tau", "ankle_tau", "ankle_roll_tau", "hip_kp", "knee_kp", "ankle_kp"):
        out[k] = float(seg[k])
    dofs = [m.joint(jm[i]).dofadr[0] for i in range(12) if jm[i]]
    out["damping"] = float(np.mean(m.dof_damping[dofs]))
    out["friction"] = float(np.mean(m.dof_frictionloss[dofs]))
    for j in JOINTS:
        i = scene.POLICY_JOINTS.index(f"left_{j}_joint")
        if not e.valid[i]:
            out[f"{j}_lo"] = out[f"{j}_hi"] = np.nan
            continue
        lo, hi = np.degrees(m.jnt_range[m.joint(jm[i]).id] * e.sign[i])
        out[f"{j}_lo"], out[f"{j}_hi"] = float(min(lo, hi)), float(max(lo, hi))
    return out


if __name__ == "__main__":
    rows = [measure(r) for r in ROBOTS]
    json.dump(rows, open("measure_factors.json", "w"), indent=1)
    keys = [k for k in rows[0] if k != "robot"]
    print(f"{'factor':16s} " + " ".join(f"{r['robot'][:8]:>8s}" for r in rows))
    for k in keys:
        print(f"{k:16s} " + " ".join(f"{r[k]:8.3g}" for r in rows))
