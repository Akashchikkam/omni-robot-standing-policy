"""Measure each TRAINING robot's body the way a biomechanics table measures a human (de Leva style):
segment mass as % of total mass, segment lengths as a fraction of leg length, radius of gyration,
centre-of-mass height, foot size, hip spacing, and motor strength in body units.

Dividing by the body's own scale (total mass M, leg length L, gravity g, natural time sqrt(L/g)) turns every robot
into the same kind of numbers. The ranges over the training robots (plus the human reference) are what the next body
pool will be drawn from. Unseen test robots are not measured: their bodies must not shape the training.

    .venv/bin/python -u measure_segments.py 2>&1 | tee logs/measure_segments.log
"""
import json

import mujoco
import numpy as np

from robots import UNSEEN, stand_qpos

TRAIN = ["asimov", "g1fast", "h1", "n1", "berkeley", "apollo"]
POOL = "bodies/pool_v1"
G = 9.81
ARM_WORDS = ("shoulder", "arm", "elbow", "wrist", "hand")
HEAD_WORDS = ("neck", "head")
# de Leva (1996) adult male mass fractions (as given by the user); each leg segment is "each side"
HUMAN = dict(torso=43.46, head=6.94, arms=2 * (2.71 + 1.62 + 0.61), thigh=14.16, shin=4.33, foot=1.37)


def subtree(m, root):
    out = [root]
    for b in range(m.nbody):
        p = b
        while p > 0 and p != root:
            p = m.body_parentid[p]
        if p == root and b != root:
            out.append(b)
    return out


def ancestors(m, b):
    out = [b]
    while b > 0:
        b = m.body_parentid[b]
        out.append(b)
    return out


def leg_root(m, b, other=None):
    """Top body of this leg: the child of the body where the two legs meet (the pelvis), not the root body
    (on T1 the legs hang from a waist link, so 'child of the root' would put the whole torso in the thigh)."""
    if other is None:
        while m.body_parentid[b] != 1:
            b = m.body_parentid[b]
        return b
    meet = set(ancestors(m, other))
    while m.body_parentid[b] not in meet:
        b = m.body_parentid[b]
    return b


def seg_inertia(m, d, bodies, axis):
    """Combined mass, centre of mass and moment of inertia about `axis` (through the segment's CoM)."""
    ms = np.array([m.body_mass[b] for b in bodies])
    com = (ms[:, None] * d.xipos[bodies]).sum(0) / ms.sum()
    I = np.zeros((3, 3))
    for b, mb in zip(bodies, ms):
        R = d.ximat[b].reshape(3, 3)
        r = d.xipos[b] - com
        I += R @ np.diag(m.body_inertia[b]) @ R.T + mb * (r @ r * np.eye(3) - np.outer(r, r))
    return ms.sum(), com, axis @ I @ axis


def load(name):
    if name in UNSEEN:        # measured only (to see the range of real robots), never trained on
        from robots import load_robots
        r = load_robots(("asimov", name))[name]
        return r.model, dict(joint_map=r.joint_map, sign=list(r.sign), stand_z=r.stand_z)
    return (mujoco.MjModel.from_binary_path(f"{POOL}/{name}_00.mjb"),
            json.load(open(f"{POOL}/{name}_00.json")))


def measure(name):
    m, meta = load(name)
    return measure_model(m, meta, name)


def measure_model(m, meta, name):
    jmap, sign = meta["joint_map"], np.array(meta["sign"])
    d = mujoco.MjData(m)
    d.qpos[:] = stand_qpos(m, sign, meta["stand_z"], jmap)
    mujoco.mj_forward(m, d)
    M = m.body_subtreemass[1]
    jid = lambda k: m.joint(jmap[k]).id
    body = lambda k: m.jnt_bodyid[jid(k)]
    anchor = lambda k: d.xanchor[jid(k)].copy()

    r = dict(robot=name, mass_kg=M)
    legs = []
    for side, o in (("L", 0), ("R", 6)):
        hip, knee, ank = body(o + 0), body(o + 3), body(o + 4)
        leg = subtree(m, leg_root(m, hip, body(6 - o)))
        shin_foot = subtree(m, knee)
        foot = subtree(m, ank)
        thigh = [b for b in leg if b not in shin_foot]
        shin = [b for b in shin_foot if b not in foot]
        lat = np.array([0.0, 1.0, 0.0])                         # sagittal-plane rotation axis (sideways)
        tl = np.linalg.norm(anchor(o + 3) - anchor(o + 0))
        sl = np.linalg.norm(anchor(o + 4) - anchor(o + 3))
        ank_h = anchor(o + 4)[2]
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in foot and (m.geom_contype[g] or m.geom_conaffinity[g])]
        xs = [d.geom_xpos[g][0] + s * m.geom_rbound[g] * (m.geom_type[g] == 2) for g in geoms for s in (-1, 1)]
        ys = [d.geom_xpos[g][1] + s * m.geom_rbound[g] * (m.geom_type[g] == 2) for g in geoms for s in (-1, 1)]
        legs.append(dict(
            thigh=seg_inertia(m, d, thigh, lat), shin=seg_inertia(m, d, shin, lat), foot=seg_inertia(m, d, foot, lat),
            tl=tl, sl=sl, ank_h=ank_h, foot_len=max(xs) - min(xs), foot_w=max(ys) - min(ys),
            hip=anchor(o + 0)))
    L = np.mean([g["tl"] + g["sl"] + g["ank_h"] for g in legs])      # straight-leg length, hip joint to sole
    leg_mass = sum(g[s][0] for g in legs for s in ("thigh", "shin", "foot"))
    upper = [b for b in range(1, m.nbody) if all(b not in subtree(m, leg_root(m, body(o), body(6 - o))) for o in (0, 6))]
    names = {b: (mujoco.mj_id2name(m, 1, b) or "").lower() for b in upper}
    arms = sum(m.body_mass[b] for b in upper if any(w in names[b] for w in ARM_WORDS))
    head = sum(m.body_mass[b] for b in upper if any(w in names[b] for w in HEAD_WORDS))
    pct = lambda x: 100 * x / M
    r.update(
        torso=pct(M - leg_mass - arms - head), head=pct(head), arms=pct(arms),
        thigh=pct(np.mean([g["thigh"][0] for g in legs])), shin=pct(np.mean([g["shin"][0] for g in legs])),
        foot=pct(np.mean([g["foot"][0] for g in legs])),
        leg_len_m=L, thigh_L=np.mean([g["tl"] for g in legs]) / L, shin_L=np.mean([g["sl"] for g in legs]) / L,
        ankle_L=np.mean([g["ank_h"] for g in legs]) / L,
        thigh_rg=np.mean([np.sqrt(g["thigh"][2] / g["thigh"][0]) / g["tl"] for g in legs]),
        shin_rg=np.mean([np.sqrt(g["shin"][2] / g["shin"][0]) / g["sl"] for g in legs]),
        foot_len_L=np.mean([g["foot_len"] for g in legs]) / L, foot_w_L=np.mean([g["foot_w"] for g in legs]) / L,
        hip_w_L=abs(legs[0]["hip"][1] - legs[1]["hip"][1]) / L,
        com_L=d.subtree_com[1][2] / L,
        upper_com_L=(sum(m.body_mass[b] * d.xipos[b][2] for b in upper) / (M - leg_mass)) / L,
        T_s=np.sqrt(L / G))
    # motors in body units: torque / (M g L) is how many "body weights x leg lengths" the joint can push
    for k, key in ((0, "hip"), (3, "knee"), (4, "ankle"), (5, "ankle_roll")):
        if jmap[k] is None:
            r[key + "_tau"] = r[key + "_kp"] = float("nan")
            continue
        a = [i for i in range(m.nu) if m.actuator_trnid[i, 0] == jid(k)][0]
        r[key + "_tau"] = m.actuator_forcerange[a, 1] / (M * G * L)
        r[key + "_kp"] = m.actuator_gainprm[a, 0] / (M * G * L)        # per radian
    return r


def main():
    import subprocess, sys
    if len(sys.argv) == 3 and sys.argv[1] == "--one":          # one robot per process (building is memory-hungry)
        print(json.dumps(measure(sys.argv[2]), default=float))
        return
    rows = [measure(n) for n in TRAIN]
    for n in UNSEEN:
        print(f"building unseen robot {n} to measure it ...", flush=True)
        out = subprocess.run([sys.executable, "-u", __file__, "--one", n], capture_output=True, text=True)
        rows.append(json.loads(out.stdout.strip().splitlines()[-1]))
    cols = [("mass_kg", "mass kg", "{:6.1f}"), ("leg_len_m", "leg L m", "{:6.2f}"), ("T_s", "sqrt(L/g) s", "{:6.3f}"),
            ("torso", "torso %", "{:6.1f}"), ("head", "head %", "{:6.1f}"), ("arms", "arms %", "{:6.1f}"),
            ("thigh", "thigh % (each)", "{:6.1f}"), ("shin", "shin % (each)", "{:6.1f}"), ("foot", "foot % (each)", "{:6.1f}"),
            ("thigh_L", "thigh len / L", "{:6.2f}"), ("shin_L", "shin len / L", "{:6.2f}"), ("ankle_L", "ankle height / L", "{:6.2f}"),
            ("thigh_rg", "thigh gyration / len", "{:6.2f}"), ("shin_rg", "shin gyration / len", "{:6.2f}"),
            ("foot_len_L", "foot length / L", "{:6.2f}"), ("foot_w_L", "foot width / L", "{:6.2f}"),
            ("hip_w_L", "hip spacing / L", "{:6.2f}"), ("com_L", "CoM height / L", "{:6.2f}"),
            ("upper_com_L", "upper-body CoM / L", "{:6.2f}"),
            ("hip_tau", "hip torque / MgL", "{:6.2f}"), ("knee_tau", "knee torque / MgL", "{:6.2f}"),
            ("ankle_tau", "ankle torque / MgL", "{:6.2f}"), ("ankle_roll_tau", "ankle-roll torque / MgL", "{:6.2f}"),
            ("hip_kp", "hip kp / MgL", "{:6.1f}"), ("knee_kp", "knee kp / MgL", "{:6.1f}"),
            ("ankle_kp", "ankle kp / MgL", "{:6.1f}")]
    print(f"\n{'':24s}" + "".join(f"{r['robot'][:8]:>9s}" for r in rows) + "  train min-max  unseen min-max  all min-max  human",
          flush=True)
    nt = len(TRAIN)
    for key, label, fmt in cols:
        vals = np.array([r[key] for r in rows], float)
        hum = HUMAN.get(key)
        print(f"{label:24s}" + "".join(f"{fmt.format(v):>9s}" for v in vals)
              + "".join(f"{fmt.format(np.nanmin(v)):>8s}{fmt.format(np.nanmax(v)):>7s}" for v in (vals[:nt], vals[nt:], vals))
              + (f"{fmt.format(hum):>8s}" if hum is not None else ""), flush=True)
    json.dump(rows, open("logs/measure_segments.json", "w"), indent=1, default=float)
    print("\nsaved logs/measure_segments.json", flush=True)


if __name__ == "__main__":
    main()
