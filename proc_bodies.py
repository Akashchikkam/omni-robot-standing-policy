"""Procedural humanoids (§5.61): bodies NOT derived from any existing robot, spread evenly
over every range (Latin hypercube: each range cut into n slices, every slice used by exactly one body).

Every number comes from the common body formula (body_formula.train_ranges, widened 35 %, floor 0.5 x minimum):
total mass, leg length, segment masses (% of total), segment lengths (fraction of leg length), hip width, foot length,
arm mass, and motor stiffness / torque in body units (x M g L). Each body has the 13 joints the policy controls
(per leg hip pitch/roll/yaw, knee, ankle pitch/roll; waist yaw), simple box/capsule links, 4 sole contact spheres per
foot, and its ideal stand pose baked into the "stand" keyframe (knee 17 deg, pelvis level, soles flat, CoM over the
middle of the soles). Difficulty d: a body's rank by distance from the middle of all ranges (0 average, 1 extreme).
Unseen test robots are never used here.
    .venv/bin/python -u proc_bodies.py --n 600 --pool pool_proc
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

import robots
from body_formula import train_ranges
from scene import POLICY_JOINTS

HERE = Path(__file__).resolve().parent
G = 9.81
KNEE_IDEAL = np.radians(17.2)


PARAMS = ("mass_kg", "leg_len_m", "thigh", "shin", "foot", "arms", "thigh_L", "shin_L", "foot_len_L", "hip_w_L",
          "hip_tau", "knee_tau", "ankle_tau", "ankle_roll_tau", "hip_kp", "knee_kp", "ankle_kp")


def spread_samples(n, rng):
    """Evenly spread (Latin hypercube) points in [0, 1] for every parameter: each range is cut into n equal slices and
    every slice is used by exactly one body. Returns (n, len(PARAMS)) and each body's difficulty d in [0, 1]: its rank
    by distance from the middle of all ranges (d = 0 the most average body, 1 the most extreme)."""
    u = np.stack([(rng.permutation(n) + rng.random(n)) / n for _ in PARAMS], axis=1)
    dist = np.abs(2 * u - 1).mean(1)
    d = np.empty(n)
    d[np.argsort(dist)] = np.arange(n) / max(n - 1, 1)
    return u, d


def ranges_from_robots(path, widen, floor):
    """Ranges covering every measured robot in `path` (min-max over them), widened by `widen` x (max - min) on each
    side, the low end never below `floor` x the minimum. A robot without a joint (NaN) is skipped for that number."""
    rows = json.load(open(path))
    out = {}
    for k in PARAMS:
        v = np.array([r[k] for r in rows if r.get(k) is not None], float)
        v = v[np.isfinite(v)]
        lo, hi = v.min(), v.max()
        w = widen * (hi - lo)
        out[k] = (max(lo - w, floor * lo, 0.0), hi + w)
    return out


def near_params(robot, n, spread, rng, rr):
    """n parameter sets near one measured robot: each number x (1 +- spread), evenly spread inside that band,
    clipped to the ranges. Returns (n, len(PARAMS)) values and each one's difficulty (0 = closest)."""
    u, d = spread_samples(n, rng)
    base = np.array([robot[k] if np.isfinite(robot.get(k, np.nan)) else robot["ankle_tau"] for k in PARAMS], float)
    lo, hi = np.array([rr[k][0] for k in PARAMS]), np.array([rr[k][1] for k in PARAMS])
    v = np.clip(base * (1 + spread * (2 * u - 1)), lo, hi)
    return v, d


LOG_SCALE = False      # --log-scale: spread values evenly in multiples (same number of bodies per power of ten)


def _spread(lo, hi, u):
    if LOG_SCALE and lo > 0:
        return float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))
    return float(lo + u * (hi - lo))


def sample_params(u, d, rr, values=None):
    p = ({k: float(values[i]) for i, k in enumerate(PARAMS)} if values is not None
         else {k: _spread(rr[k][0], rr[k][1], u[i]) for i, k in enumerate(PARAMS)})
    s = p["thigh_L"] + p["shin_L"]
    if s > 0.94:                                     # keep room for the ankle-to-sole height
        p["thigh_L"], p["shin_L"] = p["thigh_L"] * 0.94 / s, p["shin_L"] * 0.94 / s
    legs = 2 * (p["thigh"] + p["shin"] + p["foot"])
    if legs + p["arms"] > 85.0:                      # leave at least 15 % for pelvis + torso + head
        k = 85.0 / (legs + p["arms"])
        for key in ("thigh", "shin", "foot", "arms"):
            p[key] *= k
    p["torso_fwd_L"] = float((2 * u[0] - 1) * 0.04 * d)          # torso mass a little forward/back
    p["d"] = float(d)
    return p


def build_spec(p):
    M, L = p["mass_kg"], p["leg_len_m"]
    MgL = M * G * L
    pct = lambda k: max(M * p[k] / 100.0, 0.02)
    thigh, shin = p["thigh_L"] * L, p["shin_L"] * L
    ankle_h = max(L - thigh - shin, 0.03 * L)
    foot_len, foot_w, foot_h = max(p["foot_len_L"] * L, 0.05), max(0.36 * p["foot_len_L"] * L, 0.03), 0.5 * ankle_h
    hip_w = p["hip_w_L"] * L
    rest = M - 2 * (pct("thigh") + pct("shin") + pct("foot")) - pct("arms")
    m_pelvis, m_torso = 0.25 * rest, 0.75 * rest
    link = max(0.01 * M, 0.02)                       # small hip / ankle links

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
    BOX, CAP = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE
    grey = [0.75, 0.75, 0.78, 1]

    pelvis = wb.add_body(name="pelvis", pos=[0, 0, L + 0.05])
    pelvis.add_freejoint(name="root")
    pelvis.add_geom(type=BOX, size=[0.08 * L, hip_w / 2 + 0.04 * L, 0.05 * L], mass=m_pelvis, rgba=grey,
                    contype=0, conaffinity=0)
    torso = pelvis.add_body(name="torso", pos=[0, 0, 0.05 * L])
    torso.add_joint(name="waist_yaw_joint", axis=[0, 0, 1], range=[-1.0, 1.0])
    th = 0.6 * L
    torso.add_geom(type=BOX, size=[0.09 * L, hip_w / 2 + 0.05 * L, th / 2], pos=[p["torso_fwd_L"] * L, 0, th / 2],
                   mass=m_torso, rgba=grey, contype=0, conaffinity=0)
    torso.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.09 * L, 0, 0], pos=[0, 0, th + 0.1 * L],
                   mass=0.02, rgba=grey, contype=0, conaffinity=0)
    for s, y in (("left", 1), ("right", -1)):         # arms: fixed (not driven), only their mass and look
        torso.add_geom(type=CAP, size=[0.03 * L, 0.32 * L, 0], pos=[0, y * (hip_w / 2 + 0.09 * L), th - 0.32 * L],
                       mass=pct("arms") / 2, rgba=grey, contype=0, conaffinity=0)

    for s, y in (("left", 1), ("right", -1)):
        b = pelvis.add_body(name=f"{s}_hip_yaw_link", pos=[0, y * hip_w / 2, -0.03 * L])
        b.add_joint(name=f"{s}_hip_yaw_joint", axis=[0, 0, 1], range=[-0.7, 0.7])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.03 * L, 0, 0], mass=link, contype=0, conaffinity=0)
        b = b.add_body(name=f"{s}_hip_roll_link")
        b.add_joint(name=f"{s}_hip_roll_joint", axis=[1, 0, 0], range=[-0.5, 0.5])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.03 * L, 0, 0], mass=link, contype=0, conaffinity=0)
        b = b.add_body(name=f"{s}_thigh_link")
        b.add_joint(name=f"{s}_hip_pitch_joint", axis=[0, 1, 0], range=[-2.0, 1.0])
        b.add_geom(type=CAP, size=[0.045 * L, thigh / 2, 0], pos=[0, 0, -thigh / 2], mass=pct("thigh"), rgba=grey,
                   contype=0, conaffinity=0)
        b = b.add_body(name=f"{s}_shin_link", pos=[0, 0, -thigh])
        b.add_joint(name=f"{s}_knee_joint", axis=[0, 1, 0], range=[0.0, 2.4])
        b.add_geom(type=CAP, size=[0.035 * L, shin / 2, 0], pos=[0, 0, -shin / 2], mass=pct("shin"), rgba=grey,
                   contype=0, conaffinity=0)
        b = b.add_body(name=f"{s}_ankle_pitch_link", pos=[0, 0, -shin])
        b.add_joint(name=f"{s}_ankle_pitch_joint", axis=[0, 1, 0], range=[-0.8, 0.6])
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.025 * L, 0, 0], mass=link, contype=0, conaffinity=0)
        b = b.add_body(name=f"{s}_ankle_roll_link")
        b.add_joint(name=f"{s}_ankle_roll_joint", axis=[1, 0, 0], range=[-0.4, 0.4])
        b.add_geom(name=f"{s}_sole", type=BOX, size=[foot_len / 2, foot_w / 2, foot_h / 2],
                   pos=[0.15 * foot_len, 0, -ankle_h + foot_h / 2], mass=pct("foot"), rgba=[0.2, 0.2, 0.2, 1],
                   contype=1, conaffinity=1)

    def kp_tau(j):
        if "hip" in j or "waist" in j:
            kp, tau = p["hip_kp"], p["hip_tau"]
        elif "knee" in j:
            kp, tau = p["knee_kp"], p["knee_tau"]
        elif "ankle_roll" in j:
            kp, tau = p["ankle_kp"], p["ankle_roll_tau"]
        else:
            kp, tau = p["ankle_kp"], p["ankle_tau"]
        return kp * MgL, tau * MgL
    for j in POLICY_JOINTS:
        kp, tau = kp_tau(j)
        jt = spec.joint(j)
        a = spec.add_actuator(name=j.replace("_joint", ""), target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=kp, kv=kp * 0.08 * np.sqrt(L / G))
        a.forcelimited, a.forcerange = mujoco.mjtLimited.mjLIMITED_TRUE, [-tau, tau]
        a.ctrllimited, a.ctrlrange = mujoco.mjtLimited.mjLIMITED_TRUE, list(jt.range)
    model = spec.compile()
    for s in ("left", "right"):
        robots._sole_spheres(spec, model, f"{s}_ankle_roll_link", s)
    return spec


def bake_ideal_pose(r, spec):
    """Stand keyframe = ideal pose: canonical knee 17 deg, hip = -(knee + ankle), ankle so the CoM is over the soles,
    soles on the floor."""
    m, sign = r.model, r.sign
    J = {j: [POLICY_JOINTS.index(f"{s}_{j}_joint") for s in ("left", "right")] for j in ("hip_pitch", "knee", "ankle_pitch")}
    soles = [g for g in range(m.ngeom) if "_foot" in (m.geom(g).name or "") and "collision" in m.geom(g).name]

    def pose(ank):
        q = m.qpos0.copy()
        q[2] = 1.0
        for j, v in (("hip_pitch", -(KNEE_IDEAL + ank)), ("knee", KNEE_IDEAL), ("ankle_pitch", ank)):
            for k, i in enumerate(J[j]):              # canonical convention: right side mirrored
                q[m.joint(POLICY_JOINTS[i]).qposadr[0]] = sign[i] * v * (1 if k == 0 else -1)
        d = mujoco.MjData(m)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        sx = np.mean([d.geom_xpos[g][0] for g in soles])
        low = min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in soles)
        return d.subtree_com[1][0] - sx, q, low
    lo, hi = -0.6, 0.4
    s_hi = pose(hi)[0] > 0
    for _ in range(30):
        mid = (lo + hi) / 2
        if (pose(mid)[0] > 0) == s_hi:
            hi = mid
        else:
            lo = mid
    off, q, low = pose((lo + hi) / 2)
    q[2] = 1.0 - low + 0.001
    ctrl = [q[m.jnt_qposadr[m.actuator_trnid[i, 0]]] for i in range(m.nu)]
    for k in list(spec.keys):
        spec.delete(k)
    spec.add_key(name="stand", qpos=q.tolist(), ctrl=ctrl)
    return spec.compile(), float(q[2]), float(np.degrees((lo + hi) / 2)), float(off)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--pool", default="pool_proc")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--widen", type=float, default=0.35)
    ap.add_argument("--floor", type=float, default=0.5)
    ap.add_argument("--robots-json", default="", help="ranges from these measured robots (e.g. measure_all_robots.json) "
                    "instead of the training robots")
    ap.add_argument("--log-scale", action="store_true", help="spread each range in multiples (log scale): as many "
                    "bodies between 0.1 and 1 as between 1 and 10 (ranges starting at 0 stay linear)")
    ap.add_argument("--near", type=int, default=0, help="also this many bodies near EACH robot in --robots-json")
    ap.add_argument("--near-spread", type=float, default=0.15, help="near bodies: each number x (1 +- this)")
    args = ap.parse_args()
    global LOG_SCALE
    LOG_SCALE = args.log_scale
    out = HERE / "bodies" / args.pool
    out.mkdir(parents=True, exist_ok=True)
    rr = (ranges_from_robots(args.robots_json, args.widen, args.floor) if args.robots_json
          else train_ranges(args.widen, args.floor))
    print("ranges: " + "  ".join(f"{k} {rr[k][0]:.3g}-{rr[k][1]:.3g}" for k in PARAMS), flush=True)
    ref = robots._finish("asimov", robots.scene.build_model()[0], None)[0].model
    rng = np.random.default_rng(args.seed)
    U, D = spread_samples(args.n, rng)
    jobs = [(f"proc_{k:03d}", U[k], 0.3 + 0.7 * float(D[k]), None) for k in range(args.n)]   # spread: d 0.3-1
    if args.near:
        for robot in json.load(open(args.robots_json)):
            V, Dn = near_params(robot, args.near, args.near_spread, rng, rr)
            jobs += [(f"near_{robot['robot']}_{k:02d}", None, 0.4 * float(Dn[k]), V[k]) for k in range(args.near)]
    t0, sign0, kept = time.time(), None, 0
    for k, (name, u, d, values) in enumerate(jobs):
        p = sample_params(u if u is not None else np.full(len(PARAMS), 0.5), d, rr, values)
        try:
            spec = build_spec(p)
            r, spec = robots._finish("proc", spec, ref, None, ("left_ankle_roll_link", "right_ankle_roll_link"))
            model, z, ank, off = bake_ideal_pose(r, spec)
        except Exception as ex:                      # a body MuJoCo can't simulate: skip it
            print(f"{name} d {d:.2f} SKIPPED ({str(ex)[:60]})", flush=True)
            continue
        if sign0 is None:
            sign0 = r.sign.copy()
        mujoco.mj_saveModel(model, str(out / f"{name}.mjb"), None)
        meta = dict(base="proc", sign=r.sign.tolist(), joint_map=r.joint_map, foot_bodies=list(r.foot_bodies),
                    stand_z=z, variant=dict(base="proc", d=float(d), formula=p))
        (out / f"{name}.json").write_text(json.dumps(meta))
        kept += 1
        if k % 25 == 0 or k < 5:
            print(f"{name}  d {d:.2f}  mass {model.body_subtreemass[1]:5.1f} kg  leg {p['leg_len_m']:.2f} m  pelvis {z:.2f} m"
                  f"  hip kp {p['hip_kp']:.2f} knee kp {p['knee_kp']:.2f} ankle kp {p['ankle_kp']:.3f} ankle tau {p['ankle_tau']:.3f}"
                  f"  ideal ankle {ank:+.1f} deg (CoM {off * 100:+.1f} cm)", flush=True)
    print(f"done: {kept}/{len(jobs)} bodies in {time.time() - t0:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
