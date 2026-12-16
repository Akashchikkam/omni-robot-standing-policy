"""Grid of generated humanoids over the range our 11 robots span (§5.68): EVERY combination of
    body mass  3.15 - 80.9 kg  in 0.25 kg steps  (312 values: OP3 .. Apollo)
    height     51   - 183  cm  in 1.2 cm steps   (111 values: OP3 .. H2)
    payload    0, 0.5, 1, 1.5, 2 kg              (5 values: a box held in both hands, in front at waist height)
= 172,920-ish bodies (312 x 111 x 5). One human-like body shape: legs 53 % of height.
Segment lengths = human proportions x height (Drillis & Contini 1966, via Winter, Biomechanics and Motor Control of
Human Movement), each rounded to 1.2 cm. Part masses = human mass fractions (de Leva 1996) x body mass, to 0.01 kg.
Motors follow from (body mass + payload) x g x leg length, at the median ratios of the 11 robots
(measure_factors.json), rounded to 0.1. Damping, friction and joint limits: the 11 robots' medians, the same for all.
Difficulty d = how far a body is from the middle of the mass x height range (0 middle, 1 corner).
    .venv/bin/python -u proc_bodies_grid.py --pool pool_grid
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

import robots
from proc_bodies import bake_ideal_pose
from proc_bodies_fine import JNT, build_spec

HERE = Path(__file__).resolve().parent
MASSES = 3.15 + 0.25 * np.arange(312)            # 3.15 .. 80.90 kg
HEIGHTS = 51.0 + 1.2 * np.arange(111)            # 51.0 .. 183.0 cm
PAYLOADS = (0.0, 0.5, 1.0, 1.5, 2.0)
# human segment lengths as a fraction of height (legs 53 %)
LEN_H = dict(thigh_len=0.245, shin_len=0.246, ankle_h=0.039, torso_len=0.288, head_len=0.182, foot_len=0.152,
             foot_w=0.055, hip_w=0.105, shoulder_w=0.259, upper_arm_len=0.186, forearm_len=0.254)
# human mass fractions (de Leva): per side for limbs; pelvis = de Leva's lower trunk, torso = the rest of the trunk
MASS_F = dict(pelvis_mass=0.1117, torso_mass=0.3229, head_mass=0.0694, arm_mass=0.0494, thigh_mass=0.1416,
              shin_mass=0.0433, foot_mass=0.0137)
LINK_F = 0.003                                     # each small hip / ankle joint link, taken from the thigh / foot


def snap(x, step):
    return float(max(np.round(x / step) * step, step))


def fixed_from_robots():
    rows = json.load(open(HERE / "measure_factors.json"))
    med = lambda k, drop0=False: float(np.median([r[k] for r in rows if np.isfinite(r[k]) and not (drop0 and r[k] == 0)]))
    out = {k: med(k) for k in ("hip_tau", "knee_tau", "ankle_tau", "ankle_roll_tau", "hip_kp", "knee_kp", "ankle_kp")}
    for j in JNT:
        out[f"{j}_lo"], out[f"{j}_hi"] = med(f"{j}_lo", True), med(f"{j}_hi", True)
    out["damping_bu"], out["friction_bu"] = 0.0, 0.0     # the robots' median is 0 for both
    return out


UPPER = ("torso_mass", "head_mass", "arm_mass")     # upper body; the rest (pelvis + legs) is rescaled to keep the total


def params(mass, height, payload, fixed, upper=1.0):
    p = dict(fixed)
    for k, f in LEN_H.items():
        p[k] = snap(f * height, 1.2)
    p["upper_com_fwd"], p["upper_com_h"] = 0.0, 0.5 * p["torso_len"]
    up = MASS_F["torso_mass"] + MASS_F["head_mass"] + 2 * MASS_F["arm_mass"]          # 0.491 of the body (human)
    rest = 1.0 - up * upper                                                              # top-heavy: legs lighter
    for k, f in MASS_F.items():
        p[k] = round(f * mass * (upper if k in UPPER else rest / (1.0 - up)), 2)
    link = round(LINK_F * mass, 3)
    p["thigh_mass"] = round(p["thigh_mass"] - 2 * link, 2)
    p["foot_mass"] = round(p["foot_mass"] - link, 2)
    p.update(hip_yaw_mass=link, hip_roll_mass=link, ankle_link_mass=link)
    p["payload_kg"], p["payload_fwd_cm"], p["payload_up_cm"] = payload, snap(0.12 * height, 1.2), snap(0.07 * height, 1.2)
    p["total_mass_set"] = mass + payload           # motors follow body + payload
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="pool_grid")
    ap.add_argument("--limit", type=int, default=0, help="build only this many (a test)")
    ap.add_argument("--upper", default="1.0", help="upper-body mass factor(s), e.g. '1.3,1.6' (top-heavy bodies, §5.69)")
    ap.add_argument("--every", default="1,1,1", help="take every n-th mass, height, payload (a lighter grid)")
    ap.add_argument("--payloads", default="", help="override payloads, e.g. '0'")
    args = ap.parse_args()
    out = HERE / "bodies" / args.pool
    out.mkdir(parents=True, exist_ok=True)
    fixed = fixed_from_robots()
    (out / "_spec.txt").write_text(json.dumps(dict(masses=[MASSES[0], MASSES[-1], 0.25], heights=[HEIGHTS[0], HEIGHTS[-1], 1.2],
                                                    payloads=PAYLOADS, lengths_x_height=LEN_H, mass_fractions=MASS_F,
                                                    fixed=fixed), indent=1))
    ref = robots._finish("asimov", robots.scene.build_model()[0], None)[0].model
    em, eh, ep = (int(x) for x in args.every.split(","))
    pls = [float(x) for x in args.payloads.split(",")] if args.payloads else list(PAYLOADS)
    jobs = [(m, h, pl, float(u)) for u in args.upper.split(",") for m in MASSES[::em] for h in HEIGHTS[::eh] for pl in pls[::ep]]
    if args.limit:
        jobs = jobs[:: max(len(jobs) // args.limit, 1)][: args.limit]
    mn, hn = (MASSES - MASSES.mean()) / np.ptp(MASSES) * 2, (HEIGHTS - HEIGHTS.mean()) / np.ptp(HEIGHTS) * 2
    t0, kept, bad = time.time(), 0, 0
    for i, (m, h, pl, u) in enumerate(jobs):
        name = f"g_m{m:05.2f}_h{h:05.1f}_p{pl:.1f}" + (f"_u{u:.1f}" if u != 1.0 else "")
        if (out / f"{name}.json").exists():
            kept += 1
            continue
        d = float(max(abs(mn[np.argmin(abs(MASSES - m))]), abs(hn[np.argmin(abs(HEIGHTS - h))])))
        try:
            spec = build_spec(params(m, h, pl, fixed, u))
            r, spec = robots._finish("proc", spec, ref, None, ("left_ankle_roll_link", "right_ankle_roll_link"))
            model, z, ank, off = bake_ideal_pose(r, spec)
        except Exception as ex:
            bad += 1
            print(f"{name} SKIPPED ({str(ex)[:70]})", flush=True)
            continue
        mujoco.mj_saveModel(model, str(out / f"{name}.mjb"), None)
        meta = dict(base="proc", sign=r.sign.tolist(), joint_map=r.joint_map, foot_bodies=list(r.foot_bodies),
                    stand_z=z, variant=dict(base="proc", d=d, mass=float(m), height=float(h), payload=float(pl), upper=u))
        (out / f"{name}.json").write_text(json.dumps(meta))
        kept += 1
        if i % 5000 == 0:
            el = time.time() - t0
            print(f"{i:>7,}/{len(jobs):,}  {name}  pelvis {z * 100:5.1f} cm  ({el / 60:5.1f} min, "
                  f"~{el / max(i, 1) * (len(jobs) - i) / 60:5.0f} min left)", flush=True)
    print(f"done: {kept:,} bodies ({bad} skipped) in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
