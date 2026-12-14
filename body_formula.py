"""Body variants from one common formula, in body units (de Leva style):

    segment mass   = segment %  x total mass M
    segment length = fraction   x leg length L
    motor torque   = value      x M g L        (kp per radian likewise)
    time unit      = sqrt(L / g)

Each TRAINING robot is morphed to target numbers drawn from a range. First stage: the range of the 6 training
robots only (logs/measure_segments.json); unseen robots are kept aside (never built, never measured here).
Every body is measured again after building, so we see target vs what we actually got.

    .venv/bin/python -u body_formula.py --n 3 2>&1 | tee logs/body_formula_try.log
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import mujoco
import numpy as np

import robots
from measure_segments import TRAIN, ancestors, leg_root, measure_model, subtree

G = 9.81
KEYS = ["thigh", "shin", "foot", "arms", "thigh_L", "shin_L", "foot_len_L", "hip_w_L",
        "hip_tau", "knee_tau", "ankle_tau", "ankle_roll_tau", "hip_kp", "knee_kp", "ankle_kp"]


def train_ranges(widen=0.0, floor=0.0):
    """min-max of each number over the 6 training robots, widened by `widen` x (max - min) on each side; the low end
    never below `floor` x the training minimum (so widening can't give e.g. zero-stiffness ankles)."""
    rows = [r for r in json.load(open("logs/measure_segments.json")) if r["robot"] in TRAIN]
    out = {}
    for k in KEYS + ["mass_kg", "leg_len_m"]:
        v = np.array([r[k] for r in rows], float)
        lo, hi = np.nanmin(v), np.nanmax(v)
        w = widen * (hi - lo)
        out[k] = (max(lo - w, floor * lo, 0.0), hi + w)
    return out


def _groups(m, jmap):
    """Body names of each segment group in the compiled model."""
    jb = lambda k: m.jnt_bodyid[m.joint(jmap[k]).id]
    g = {"thigh": [], "shin": [], "foot": [], "hip_root": []}
    legs = set()
    for o in (0, 6):
        root = leg_root(m, jb(o), jb(6 - o))
        leg, sf, ft = subtree(m, root), subtree(m, jb(o + 3)), subtree(m, jb(o + 4))
        legs |= set(leg)
        g["hip_root"].append(root)
        g["thigh"] += [b for b in leg if b not in sf]
        g["shin"] += [b for b in sf if b not in ft]
        g["foot"] += ft
    upper = [b for b in range(1, m.nbody) if b not in legs]
    nm = lambda b: (mujoco.mj_id2name(m, 1, b) or "").lower()
    from measure_segments import ARM_WORDS
    g["arms"] = [b for b in upper if any(w in nm(b) for w in ARM_WORDS)]
    g["rest"] = [b for b in upper if b not in g["arms"]]
    return {k: [nm(b) for b in v] for k, v in g.items()}


def make_formula_variant(base, rng, rng_ranges, ref_model, d=1.0):
    """d = 0: the robot as built; d = 1: every number drawn anywhere in the range (in between: part way)."""
    assert base not in robots.UNSEEN
    spec, jmap, feet = robots.base_spec(base)
    robots._strip_visual(spec)                       # explicit masses/inertias so they can be rescaled
    r0, _ = robots._finish(base, spec.copy(), ref_model if base != "asimov" else None, jmap, feet)
    meta0 = dict(joint_map=r0.joint_map, sign=list(r0.sign), stand_z=r0.stand_z)
    cur = measure_model(r0.model, meta0, base)
    groups = _groups(r0.model, r0.joint_map)
    tgt = {k: cur[k] + d * (rng.uniform(*rng_ranges[k]) - cur[k]) for k in KEYS if not np.isnan(cur[k])}

    # 1) overall size and mass: L from the range, M = M_base * s^3 * f (kept inside the mass range)
    L_t = cur["leg_len_m"] + d * (rng.uniform(*rng_ranges["leg_len_m"]) - cur["leg_len_m"])
    s = L_t / cur["leg_len_m"]
    M_t = float(np.clip(cur["mass_kg"] * s ** 3 * (1.0 + d * rng.uniform(-0.3, 0.4)), *rng_ranges["mass_kg"]))
    robots._scale_spec(spec, s, 1.0, 1.0)
    bodies = {b.name.lower(): b for b in spec.bodies}

    # 2) mass distribution: each group set exactly to its target % of M_t, the rest of the body takes what is left
    def group_mass(names):
        return sum(bodies[n].mass for n in names)

    def scale_mass(names, k):
        for n in names:
            b = bodies[n]
            b.mass = b.mass * k
            b.inertia = [x * k for x in b.inertia]
    if cur["arms"] < 0.5:                          # no arms on this robot: nothing to redistribute
        tgt["arms"] = cur["arms"]
    taken = 0.0
    for gname, n_each in (("thigh", 2), ("shin", 2), ("foot", 2), ("arms", 1)):
        want = tgt[gname] / 100 * M_t * n_each
        have = group_mass(groups[gname])
        if have > 1e-6:
            scale_mass(groups[gname], want / have)
            taken += want
    scale_mass(groups["rest"], (M_t - taken) / group_mass(groups["rest"]))

    # 3) segment lengths: knee body at the end of the thigh, ankle body at the end of the shin
    tgt["shin_L"] = 1.0 - tgt["thigh_L"] - cur["ankle_L"]
    jm = r0.joint_map
    for idx, key in ((3, "thigh_L"), (4, "shin_L")):
        for o in (0, 6):
            b = robots._body_of_joint(spec, jm[o + idx])
            b.pos = [x * tgt[key] / cur[key] for x in b.pos]
    # hip spacing: move each leg's top body sideways
    for n in groups["hip_root"]:
        b = bodies[n]
        dy = (tgt["hip_w_L"] - cur["hip_w_L"]) * L_t / 2      # shift, not scale: on H1 the sideways offset
        b.pos = [b.pos[0], b.pos[1] + np.sign(b.pos[1]) * dy, b.pos[2]]   # sits lower in the hip chain
    # foot length: spread the sole spheres around their centre
    ff = tgt["foot_len_L"] / cur["foot_len_L"]
    by_name = {g.name: g for g in spec.geoms}
    for side in ("left", "right"):
        gs = [by_name[f"{side}_foot{i}_collision"] for i in range(1, 5)]
        c = np.mean([np.array(g.pos) for g in gs], axis=0)
        for g in gs:
            g.pos = (c + (np.array(g.pos) - c) * ff).tolist()

    # 4) motors in M g L units (L after length changes ~ thigh+shin+ankle; re-measured below)
    MgL = M_t * G * L_t
    MgL0 = cur["mass_kg"] * G * cur["leg_len_m"]
    which = {0: "hip", 1: "hip", 2: "hip", 3: "knee", 4: "ankle", 5: "ankle_roll"}
    joint_key = {}
    for o in (0, 6):
        for i, key in which.items():
            if jm[o + i]:
                joint_key[jm[o + i]] = key
    mr = M_t / cur["mass_kg"]
    for a in spec.actuators:
        key = joint_key.get(a.target)
        if key is None:                                # arms / waist: size-matched only
            k = mr * s
            a.gainprm[0] *= k; a.biasprm[1] *= k; a.biasprm[2] *= np.sqrt(k * mr) * s
            if a.forcerange[1] > a.forcerange[0]:
                a.forcerange = [x * k for x in a.forcerange]
            continue
        # scale each motor by its type's target/current ratio (body units), so every joint keeps its own
        # strength relative to the others (hip roll/yaw vs hip pitch, ankle roll vs ankle pitch) and d = 0
        # reproduces the real robot exactly. Before 2026-12-07 all hip joints were SET to the hip-pitch value
        # and ankle roll kp to ankle pitch kp (e.g. Apollo hip roll torque 494 -> 342 Nm even at d = 0).
        kp_key = "ankle_kp" if key == "ankle_roll" else key + "_kp"
        k = tgt[kp_key] / cur[kp_key] * MgL / MgL0
        kp_new = a.gainprm[0] * k
        a.gainprm[0] = kp_new; a.biasprm[1] = -kp_new; a.biasprm[2] *= np.sqrt(k * mr) * s
        if a.forcerange[1] > a.forcerange[0] and key + "_tau" in tgt:
            t = a.forcerange[1] * tgt[key + "_tau"] / cur[key + "_tau"] * MgL / MgL0
            a.forcerange = [-t, t]

    r, _ = robots._finish(f"{base}~", spec, ref_model if base != "asimov" else None, jmap, feet)
    got = measure_model(r.model, dict(joint_map=r.joint_map, sign=list(r.sign), stand_z=r.stand_z), base)
    tgt.update(mass_kg=M_t, leg_len_m=L_t)
    # numbers the critic (never the policy) sees, same names as the old pool
    r.variant = dict(base=base, d=float(d), scale=L_t / cur["leg_len_m"], mass=M_t / cur["mass_kg"],
                     upper=(100 - 2 * (tgt["thigh"] + tgt["shin"] + tgt["foot"])) /
                           (100 - 2 * (cur["thigh"] + cur["shin"] + cur["foot"])),
                     kp=tgt["knee_kp"] / cur["knee_kp"], torque=tgt["knee_tau"] / cur["knee_tau"],
                     foot=tgt["foot_len_L"] / cur["foot_len_L"],
                     formula={k: float(v) for k, v in tgt.items()})
    return r, tgt, got, spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bases", default=",".join(TRAIN))
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--widen", type=float, default=0.0, help="0 = exactly the training robots' range")
    ap.add_argument("--floor", type=float, default=0.0, help="low end never below this x the training minimum")
    ap.add_argument("--pool", default=None, help="save bodies to bodies/<pool> (default: only test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0, help="continue a stopped build: skip bodies before this index "
                    "(their random draws are still taken, so later bodies are identical)")
    args = ap.parse_args()
    rr = train_ranges(args.widen, args.floor)
    ref = robots._finish("asimov", robots.scene.build_model()[0], None)[0].model
    show = ["mass_kg", "leg_len_m", "thigh", "shin", "foot", "arms", "thigh_L", "shin_L", "foot_len_L", "hip_w_L",
            "knee_tau", "ankle_tau", "ankle_roll_tau", "knee_kp", "ankle_kp"]
    print("ranges (training robots" + (f", widened {args.widen:.0%}" if args.widen else "") + "):")
    print("   " + "  ".join(f"{k} {rr[k][0]:.2f}-{rr[k][1]:.2f}" for k in show), flush=True)
    for base in args.bases.split(","):
        rng = np.random.default_rng(zlib.crc32(base.encode()) + 1000 * args.seed)
        if args.start:                                         # draws per body: one per formula number + size + mass
            spec0, jm0, ft0 = robots.base_spec(base)
            robots._strip_visual(spec0)
            r0, _ = robots._finish(base, spec0, ref if base != "asimov" else None, jm0, ft0)
            cur = measure_model(r0.model, dict(joint_map=r0.joint_map, sign=list(r0.sign), stand_z=r0.stand_z), base)
            per_body = sum(not np.isnan(cur[k]) for k in KEYS) + 2
            for _ in range(args.start * per_body):
                rng.uniform()
        for i in range(args.start, args.n + 1):
            d = 0.0 if i == 0 else (i - 0.5) / args.n          # spread evenly, like build_pool.py
            t = time.time()
            r, tgt, got, spec = make_formula_variant(base, rng, rr, ref, d)
            ok_sign = True
            print(f"\n{base}_{i:02d}  d {d:.2f}  ({time.time() - t:.1f}s)  stand height {r.stand_z:.2f} m", flush=True)
            print("   target " + " ".join(f"{k} {tgt.get(k, float('nan')):6.2f}" for k in show), flush=True)
            print("   got    " + " ".join(f"{k} {got[k]:6.2f}" for k in show), flush=True)
            if args.pool:
                out = Path("bodies") / args.pool
                out.mkdir(parents=True, exist_ok=True)
                mujoco.mj_saveModel(r.model, str(out / f"{base}_{i:02d}.mjb"), None)
                (out / f"{base}_{i:02d}.json").write_text(json.dumps(dict(
                    base=base, sign=r.sign.tolist(), joint_map=r.joint_map, foot_bodies=list(r.foot_bodies),
                    stand_z=float(r.stand_z), variant=r.variant)))


if __name__ == "__main__":
    main()
