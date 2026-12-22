"""Fine-step generated humanoids (§5.67): every body factor gets its own range and its own step, in physical units.

Ranges: min .. max over the 11 measured robots (measure_factors.json), widened 25 % on each side (low end never below
half the smallest robot's value). Steps (agreed with the user, 2026-12-15):
    masses (thigh, shin, foot, each arm, head, pelvis, torso)          kg       0.01
    lengths (thigh, shin, ankle height, foot length/width, hip width,
             torso, shoulder width, upper arm, forearm, head,
             torso centre of mass forward/height)                     cm       0.5
    joint angle limits (hip pitch/roll/yaw, knee, ankle pitch/roll)   degrees  0.1
    motor stiffness / torque limits, joint damping / friction: sampled in proportion to body size (x M g L), then
    rounded to 0.1 Nm/rad, 0.1 Nm, 0.01 Nm*s/rad, 0.01 Nm - so a 3 kg robot never gets a 300 Nm knee.
Total mass, leg length and height follow from the parts.
Evenly spread (Latin hypercube): each factor's range is cut into N equal slices (N = the largest number of steps any
factor has), every slice used by one body; factors with fewer steps get each step used several times.
Each body: the 13 policy joints, simple shapes, fixed arms, 4 sole contact spheres per foot, ideal stand pose baked in.
    .venv/bin/python -u proc_bodies_fine.py --pool pool_fine
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

import robots
from proc_bodies import bake_ideal_pose
from scene import POLICY_JOINTS

HERE = Path(__file__).resolve().parent
G = 9.81
MASS = ("thigh_mass", "shin_mass", "foot_mass", "arm_mass", "head_mass", "pelvis_mass", "torso_mass")
LEN = ("thigh_len", "shin_len", "ankle_h", "foot_len", "foot_w", "hip_w", "torso_len", "shoulder_w", "upper_arm_len",
       "forearm_len", "head_len", "upper_com_fwd", "upper_com_h")
JNT = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ANG = tuple(f"{j}_{e}" for j in JNT for e in ("lo", "hi"))
MOTOR = ("hip_tau", "knee_tau", "ankle_tau", "ankle_roll_tau", "hip_kp", "knee_kp", "ankle_kp", "damping_bu", "friction_bu")
STEP = {**{k: 0.01 for k in MASS}, **{k: 0.5 for k in LEN}, **{k: 0.1 for k in ANG}}
BAD = {("t1", "shoulder_w")}          # measurement glitches left out of the ranges (T1's arm roots are mis-detected)


def ranges(rows, widen=0.25, floor=0.5):
    for r in rows:                     # damping / friction in body units, like the motors
        M, L = r["total_mass"], r["leg_len"] / 100
        r["damping_bu"] = r["damping"] / (M * G * L * np.sqrt(L / G))
        r["friction_bu"] = r["friction"] / (M * G * L)
    out = {}
    for k in MASS + LEN + ANG + MOTOR:
        v = np.array([r[k] for r in rows if (r["robot"], k) not in BAD], float)
        v = v[np.isfinite(v)]
        if k in LEN and k != "upper_com_fwd" or k in ANG and k.startswith(("knee", "ankle")):
            v = v[v != 0]              # 0 = not found on that robot (no elbow, unlimited joint)
        if k in ANG:
            v = v[v != 0]
        lo, hi = v.min(), v.max()
        w = widen * (hi - lo)
        a, b = lo - w, hi + w
        if k in MASS + MOTOR or k in LEN and k != "upper_com_fwd":
            a = max(a, floor * lo, 0.0)
        if k in ANG:
            a, b = max(a, -180.0), min(b, 180.0)
        out[k] = (float(a), float(b))
    for j in JNT:                      # keep room for the stand pose: lo <= -5 deg, hi >= +5 deg (knee: lo <= 0, hi >= 60)
        lo, hi = out[f"{j}_lo"], out[f"{j}_hi"]
        out[f"{j}_lo"] = (lo[0], min(lo[1], 0.0 if j == "knee" else -5.0))
        out[f"{j}_hi"] = (max(hi[0], 60.0 if j == "knee" else 5.0), hi[1])
    return out


def lhs(n, k, rng):
    return np.stack([(rng.permutation(n) + rng.random(n)) / n for _ in range(k)], axis=1)


def sample(u, rr):
    keys = MASS + LEN + ANG + MOTOR
    p = {}
    for x, k in zip(u, keys):
        lo, hi = rr[k]
        v = lo + x * (hi - lo)
        p[k] = float(np.round(v / STEP[k]) * STEP[k]) if k in STEP else float(v)
    for k in MASS:
        p[k] = max(p[k], 0.01)
    for k in LEN:
        if k != "upper_com_fwd":
            p[k] = max(p[k], 0.5)
    p["upper_com_h"] = min(p["upper_com_h"], p["torso_len"] + 0.5 * p["head_len"])
    return p


def build_spec(p):
    cm = lambda k: p[k] / 100.0
    thigh, shin, ank = cm("thigh_len"), cm("shin_len"), cm("ankle_h")
    L = thigh + shin + ank
    M = p.get("total_mass_set") or (p["pelvis_mass"] + p["torso_mass"] + p["head_mass"]
                                    + 2 * (p["arm_mass"] + p["thigh_mass"] + p["shin_mass"] + p["foot_mass"]))
    link = lambda k, f: max(p.get(k, f * M), 0.001)       # small joint links: their own mass share if given
    MgL = M * G * L
    spec = mujoco.MjSpec()
    spec.compiler.degree = False     # §5.85 joint limits below are in radians (were read as degrees: legs locked)
    spec.option.timestep = 0.005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    wb = spec.worldbody
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=1,
                friction=[1.0, 0.005, 0.0001], rgba=[0.3, 0.35, 0.4, 1])
    wb.add_light(pos=[0, 0, 4], dir=[0, 0, -1])
    BOX, CAP, SPH = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_SPHERE
    grey, vis = [0.75, 0.75, 0.78, 1], dict(contype=0, conaffinity=0)
    hip_w, tl, sw = cm("hip_w"), cm("torso_len"), cm("shoulder_w")
    pelvis = wb.add_body(name="pelvis", pos=[0, 0, L + 0.05])
    pelvis.add_freejoint(name="root")
    pelvis.add_geom(type=BOX, size=[0.06 * L, hip_w / 2 + 0.03 * L, 0.04 * L], mass=p["pelvis_mass"], rgba=grey, **vis)
    torso = pelvis.add_body(name="torso")
    torso.add_joint(name="waist_yaw_joint", axis=[0, 0, 1], range=[-1.0, 1.0])
    torso.add_geom(type=SPH, size=[0.02 * L, 0, 0], pos=[cm("upper_com_fwd"), 0, cm("upper_com_h")],
                   mass=p["torso_mass"], rgba=[0.6, 0.6, 0.65, 0.3], **vis)          # torso mass at its CoM
    torso.add_geom(type=BOX, size=[0.07 * L, max(sw, hip_w) / 2, tl / 2], pos=[0, 0, tl / 2], mass=0.001, rgba=grey, **vis)
    hl = cm("head_len")
    torso.add_geom(type=SPH, size=[max(hl / 2, 0.02), 0, 0], pos=[0, 0, tl + hl / 2], mass=max(p["head_mass"], 0.001),
                   rgba=grey, **vis)
    ua, fa = cm("upper_arm_len"), cm("forearm_len")
    frac = ua / max(ua + fa, 1e-3)
    for y in (1, -1):                  # arms: fixed (not driven), hanging at the shoulders
        x0 = [0, y * sw / 2, tl]
        torso.add_geom(type=CAP, size=[0.02 * L, max(ua / 2, 0.005), 0], pos=[x0[0], x0[1], tl - ua / 2],
                       mass=max(p["arm_mass"] * frac, 0.001), rgba=grey, **vis)
        torso.add_geom(type=CAP, size=[0.018 * L, max(fa / 2, 0.005), 0], pos=[x0[0], x0[1], tl - ua - fa / 2],
                       mass=max(p["arm_mass"] * (1 - frac), 0.001), rgba=grey, **vis)
    if p.get("payload_kg", 0) > 0:    # carried box: held in both hands, in front at waist height
        torso.add_geom(type=BOX, size=[0.03 * L, 0.06 * L, 0.04 * L], pos=[p["payload_fwd_cm"] / 100, 0, p["payload_up_cm"] / 100],
                       mass=p["payload_kg"], rgba=[0.85, 0.55, 0.2, 1], **vis)
    rad = lambda k: np.radians(p[k])
    for s, y in (("left", 1), ("right", -1)):
        def rng_of(j):                 # canonical range (left); right side mirrored for roll and yaw
            lo, hi = rad(f"{j}_lo"), rad(f"{j}_hi")
            return [lo, hi] if (y == 1 or j in ("hip_pitch", "knee", "ankle_pitch")) else [-hi, -lo]
        b = pelvis.add_body(name=f"{s}_hip_yaw_link", pos=[0, y * hip_w / 2, -0.02 * L])
        b.add_joint(name=f"{s}_hip_yaw_joint", axis=[0, 0, 1], range=rng_of("hip_yaw"))
        b.add_geom(type=SPH, size=[0.03 * L, 0, 0], mass=link("hip_yaw_mass", 0.01), **vis)
        b = b.add_body(name=f"{s}_hip_roll_link")
        b.add_joint(name=f"{s}_hip_roll_joint", axis=[1, 0, 0], range=rng_of("hip_roll"))
        b.add_geom(type=SPH, size=[0.03 * L, 0, 0], mass=link("hip_roll_mass", 0.01), **vis)
        b = b.add_body(name=f"{s}_thigh_link")
        b.add_joint(name=f"{s}_hip_pitch_joint", axis=[0, 1, 0], range=rng_of("hip_pitch"))
        b.add_geom(type=CAP, size=[0.045 * L, thigh / 2, 0], pos=[0, 0, -thigh / 2], mass=p["thigh_mass"], rgba=grey, **vis)
        b = b.add_body(name=f"{s}_shin_link", pos=[0, 0, -thigh])
        b.add_joint(name=f"{s}_knee_joint", axis=[0, 1, 0], range=rng_of("knee"))
        b.add_geom(type=CAP, size=[0.035 * L, shin / 2, 0], pos=[0, 0, -shin / 2], mass=p["shin_mass"], rgba=grey, **vis)
        b = b.add_body(name=f"{s}_ankle_pitch_link", pos=[0, 0, -shin])
        b.add_joint(name=f"{s}_ankle_pitch_joint", axis=[0, 1, 0], range=rng_of("ankle_pitch"))
        b.add_geom(type=SPH, size=[0.025 * L, 0, 0], mass=link("ankle_link_mass", 0.005), **vis)
        b = b.add_body(name=f"{s}_ankle_roll_link")
        b.add_joint(name=f"{s}_ankle_roll_joint", axis=[1, 0, 0], range=rng_of("ankle_roll"))
        fl, fw, fh = cm("foot_len"), cm("foot_w"), 0.5 * ank
        b.add_geom(name=f"{s}_sole", type=BOX, size=[fl / 2, fw / 2, fh / 2], pos=[0.15 * fl, 0, -ank + fh / 2],
                   mass=p["foot_mass"], rgba=[0.2, 0.2, 0.2, 1], contype=1, conaffinity=1)
    T = np.sqrt(L / G)
    damp = round(p["damping_bu"] * MgL * T / 0.01) * 0.01
    fric = round(p["friction_bu"] * MgL / 0.01) * 0.01
    p["damping_Nms"], p["friction_Nm"] = damp, fric
    for j in POLICY_JOINTS:
        key = "knee" if "knee" in j else "ankle_roll" if "ankle_roll" in j else "ankle" if "ankle" in j else "hip"
        kp = round(p[("ankle" if key == "ankle_roll" else key) + "_kp"] * MgL, 1)
        tau = round(p[key + "_tau"] * MgL, 1)
        p[f"{j}_kp_Nm"], p[f"{j}_tau_Nm"] = kp, tau
        jt = spec.joint(j)
        if "waist" not in j:
            jt.damping, jt.frictionloss = damp, fric
        a = spec.add_actuator(name=j.replace("_joint", ""), target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=max(kp, 0.1), kv=max(kp, 0.1) * 0.08 * T)
        a.forcelimited, a.forcerange = mujoco.mjtLimited.mjLIMITED_TRUE, [-max(tau, 0.1), max(tau, 0.1)]
        a.ctrllimited, a.ctrlrange = mujoco.mjtLimited.mjLIMITED_TRUE, list(jt.range)
    p["total_mass"], p["leg_len"] = float(sum(spec.compile().body_mass[1:])), L * 100
    model = spec.compile()
    for s in ("left", "right"):
        robots._sole_spheres(spec, model, f"{s}_ankle_roll_link", s)
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="pool_fine")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-n", type=int, default=4000)
    args = ap.parse_args()
    rows = json.load(open(HERE / "measure_factors.json"))
    rr = ranges(rows)
    steps = {k: int(round((rr[k][1] - rr[k][0]) / STEP[k])) for k in STEP}
    kmax = max(steps, key=steps.get)
    n = min(max(steps.values()), args.max_n)
    print(f"{len(rr)} factors; most steps: {kmax} ({steps[kmax]}) -> {n} bodies", flush=True)
    out = HERE / "bodies" / args.pool
    out.mkdir(parents=True, exist_ok=True)
    (out / "_ranges.txt").write_text(json.dumps(dict(ranges=rr, steps=STEP, n=n), indent=1))
    ref = robots._finish("asimov", robots.scene.build_model()[0], None)[0].model
    rng = np.random.default_rng(args.seed)
    U = lhs(n, len(MASS + LEN + ANG + MOTOR), rng)
    dist = np.abs(2 * U - 1).mean(1)
    D = np.empty(n)
    D[np.argsort(dist)] = np.arange(n) / max(n - 1, 1)
    t0, kept = time.time(), 0
    for k in range(n):
        p = sample(U[k], rr)
        name = f"proc_{k:04d}"
        try:
            spec = build_spec(p)
            r, spec = robots._finish("proc", spec, ref, None, ("left_ankle_roll_link", "right_ankle_roll_link"))
            model, z, ank, off = bake_ideal_pose(r, spec)
        except Exception as ex:
            print(f"{name} SKIPPED ({str(ex)[:70]})", flush=True)
            continue
        mujoco.mj_saveModel(model, str(out / f"{name}.mjb"), None)
        meta = dict(base="proc", sign=r.sign.tolist(), joint_map=r.joint_map, foot_bodies=list(r.foot_bodies),
                    stand_z=z, variant=dict(base="proc", d=float(D[k]), formula=p))
        (out / f"{name}.json").write_text(json.dumps(meta))
        kept += 1
        if k % 250 == 0:
            print(f"{name}  mass {p['total_mass']:6.2f} kg  leg {p['leg_len']:5.1f} cm  pelvis {z * 100:5.1f} cm  "
                  f"knee {p['left_knee_joint_kp_Nm']:.1f} Nm/rad {p['left_knee_joint_tau_Nm']:.1f} Nm  ({time.time() - t0:.0f} s)", flush=True)
    print(f"done: {kept}/{n} bodies in {time.time() - t0:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
