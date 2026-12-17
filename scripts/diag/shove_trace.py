"""Trace one shove frame by frame (§5.76): does the policy step, where does the foot land vs where it should (capture
point), what makes it fall?   .venv/bin/python -u scripts/diag/shove_trace.py runs/X robot[,robot] [speed] [dir]
dir = 'back' (pushed from behind -> falls forward) | 'front' | 'left' | 'right'"""
import sys

import numpy as np

sys.path.insert(0, ".")
from policy import load_policy
from stand_env import AsimovStandEnv

run, robots = sys.argv[1], sys.argv[2].split(",")
speed = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
dirs = sys.argv[4].split(",") if len(sys.argv) > 4 else ["back", "left"]
ANG = dict(front=180, back=0, left=270, right=90)
act, _, cfg = load_policy(run)
a = cfg["args"]
for robot in robots:
    e = AsimovStandEnv(task="recover9", push_prob=0.0, init_noise=0.0, action_limit=cfg["action_limit"], robot=robot,
                       history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=cfg["priv"],
                       joint_limits=cfg["joint_limits"])
    e.set_stance({robot: e.ideal_stance()})
    e.set_angle_language(True)
    if a.get("foot_level"):
        e.set_foot_level(a["foot_level"], 0.5, bool(a.get("foot_level_roll")))
    m = e.model
    L = e.pelvis_z0
    for dname in dirs:
        obs = e.reset(seed=0)[0]
        d = e.data
        rows, feet0, lifted, fell = [], None, [False, False], None
        for t in range(350):
            if t == 150:
                q = d.qpos[3:7]
                yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
                ang = yaw + np.radians(ANG[dname])
                d.qvel[0:2] += speed * np.array([np.cos(ang), np.sin(ang)])
                fwd, left = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
                feet0 = [d.xpos[b][:2].copy() for b in e.foot_bodies]
            obs, _, term, _, _ = e.step(act(obs))
            if t >= 150:
                c = e._foot_contacts()
                com, v = d.subtree_com[1], d.qvel[0:3]
                cp = com[:2] + v[:2] * np.sqrt(max(com[2], 0.05) / 9.81)
                fp = [d.xpos[b][:2] for b in e.foot_bodies]
                mid = (fp[0] + fp[1]) / 2
                moved = [np.linalg.norm(fp[i] - feet0[i]) * 100 for i in (0, 1)]
                lifted = [lifted[i] or not c[i] for i in (0, 1)]
                tilt = [np.degrees(np.arccos(np.clip((d.xmat[b].reshape(3, 3) @ n)[2], -1, 1))) for b, n in zip(e.foot_bodies, e._sole_n)]
                legs = [e.pol_act[i] for i in range(12) if e.valid[i]]
                sat = float(np.max(np.abs(d.actuator_force[legs]) / np.maximum(m.actuator_forcerange[legs, 1], 1e-6)))
                rows.append(dict(t=(t - 149) * 0.02, cp_f=(cp - mid) @ fwd * 100, cp_l=(cp - mid) @ left * 100,
                                 cp_dist=min(np.linalg.norm(cp - f) for f in fp) * 100, c=c.astype(int), moved=moved,
                                 tilt=max(tilt), sat=sat, v=np.linalg.norm(v[:2])))
            if term:
                fell = (t - 149) * 0.02
                break
        stepped = [i for i in (0, 1) if lifted[i] and rows[-1]["moved"][i] > 3]
        far = max(r["cp_dist"] for r in rows[:15])
        print(f"\n### {robot} ({L * 100:.0f} cm), {speed} m/s shove from the {dname}: "
              + (f"FELL {fell:.2f} s after" if fell is not None else "stood")
              + f" | stepped: {'none' if not stepped else ', '.join(('left', 'right')[i] + f' foot {rows[-1][chr(109)+chr(111)+chr(118)+chr(101)+chr(100)][i]:.0f} cm' for i in stepped)}"
              + f" | capture point up to {far:.0f} cm from the nearest foot in the first 0.3 s | max motor load {max(r['sat'] for r in rows):.0%}")
        for r in rows[::5][:12]:
            print(f"  +{r['t']:4.2f}s  speed {r['v']:.2f} m/s | capture point {r['cp_f']:+5.1f} cm fwd {r['cp_l']:+5.1f} cm left of mid-feet "
                  f"({r['cp_dist']:4.1f} cm from a foot) | feet on ground L{r['c'][0]} R{r['c'][1]} moved L{r['moved'][0]:4.1f} R{r['moved'][1]:4.1f} cm"
                  f" | worst sole tilt {r['tilt']:4.1f} deg | motor load {r['sat']:.0%}")
