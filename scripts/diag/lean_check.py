"""Sideways lean while standing quietly: share of body weight on the right foot, centre of mass sideways vs the
middle of the two feet (cm, + = toward the right foot), pelvis roll (deg, + = leaning right). 3 starts, 1-10 s,
no pushes.   .venv/bin/python scripts/diag/lean_check.py runs/X
"""
import multiprocessing as mp
import sys

import numpy as np

ROBOTS = ("asimov", "g1fast", "h1", "n1", "apollo", "r1", "t1", "op3", "adam_lite", "h1_2", "h2")


def check(job):
    run, robot = job
    sys.path.insert(0, ".")
    import mujoco
    from policy import load_policy
    from stand_env import AsimovStandEnv
    act, _, cfg = load_policy(run)
    a = cfg["args"]
    e = AsimovStandEnv(task="recover9", push_prob=0.0, init_noise=0.0, action_limit=cfg["action_limit"], robot=robot,
                       history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=cfg["priv"],
                       joint_limits=cfg["joint_limits"])
    e.set_stance({robot: e.ideal_stance()})
    if a.get("angle_language"):
        e.set_angle_language(True)
    if a.get("cmd_scale"):
        e.set_cmd_scale(True)
    if a.get("foot_level"):
        e.set_foot_level(a["foot_level"], float(str(a.get("foot_cap") or "0.5").split(":")[-1]), bool(a.get("foot_level_roll")))
    rows, f6 = [], np.zeros(6)
    for seed in range(3):
        obs = e.reset(seed=seed)[0]
        m, d = e.model, e.data
        for t in range(500):
            obs, _, term, _, _ = e.step(act(obs))
            if term:
                break
            if t < 50:
                continue
            load = [0.0, 0.0]
            for i in range(d.ncon):
                c = d.contact[i]
                g = c.geom2 if c.geom1 == e.floor_id else c.geom1 if c.geom2 == e.floor_id else None
                for s in (0, 1):
                    if g in e.foot_geoms[s]:
                        mujoco.mj_contactForce(m, d, i, f6)
                        load[s] += abs(f6[0])
            if sum(load) <= 0:
                continue
            R = d.xmat[1].reshape(3, 3)
            left = R[:, 1]                                           # pelvis left axis in the world
            fl, fr = d.xpos[e.foot_bodies[0]], d.xpos[e.foot_bodies[1]]
            mid = (fl + fr) / 2
            side = (d.subtree_com[1] - mid) @ (fl - fr) / max(np.linalg.norm(fl - fr), 1e-6)   # + = toward left foot
            roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))                                     # + = left side up = leaning right
            rows.append((load[1] / sum(load), -side * 100, roll))
    if not rows:
        return f"{robot:9s} fell before 1 s every time"
    r = np.mean(rows, 0)
    return (f"{robot:9s} weight on right foot {100 * r[0]:4.0f}%  |  centre of mass {r[1]:+5.1f} cm "
            f"({'right' if r[1] > 0 else 'left'})  |  pelvis roll {r[2]:+5.1f} deg ({'right' if r[2] > 0 else 'left'})")


if __name__ == "__main__":
    run = sys.argv[1]
    with mp.get_context("spawn").Pool(6) as pool:
        for line in pool.imap(check, [(run, r) for r in ROBOTS]):
            print(line, flush=True)
