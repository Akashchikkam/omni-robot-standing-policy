"""Apollo diagnosis (nothing trained). 1) ankle wiring: rotate each canonical ankle joint +0.15 rad (with sign) and
compare the foot's rotation (world axis) with Asimov. 2) policy on, exact body, no pushes: log tilt, CoM vs feet,
policy ankle/knee/hip commands and motor load until the fall. 3) same with ankle signs flipped, as a test.

    .venv/bin/python -u diagnose_apollo.py runs/ppo_formula_v2_backup 2>&1 | tee logs/diagnose_apollo.log
"""
import sys
import mujoco
import numpy as np
import scene
from robots import load_robots, stand_qpos
from one_student import load_one_policy
from stand_env import AsimovStandEnv

NAMES = [j.replace("_joint", "") for j in scene.POLICY_JOINTS]


def foot_rot(name):
    r = load_robots(("asimov", name))[name] if name != "asimov" else None
    env = AsimovStandEnv(robot=name)
    m, sign, jmap = env.model, env.sign, env.jmap if hasattr(env, "jmap") else None
    out = {}
    for k in (4, 5, 10, 11):
        d = mujoco.MjData(m); d.qpos[:] = env.data.qpos; env.reset(seed=0); d.qpos[:] = env.data.qpos
        mujoco.mj_forward(m, d)
        fb = env.foot_bodies[0 if k < 6 else 1]
        R0 = d.xmat[fb].reshape(3, 3).copy()
        d.qpos[env.pol_qadr[k]] += sign[k] * 0.15
        mujoco.mj_forward(m, d)
        dR = d.xmat[fb].reshape(3, 3) @ R0.T
        ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / 2
        out[NAMES[k]] = ax / 0.15
    return out


def trace(run, flip=(), seeds=3):
    act, _, cfg = load_one_policy(run)
    env = AsimovStandEnv(push_prob=0.0, task=cfg["task"], action_limit=cfg["action_limit"], robot="apollo",
                         history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"])
    for k in flip:
        env.sign[k] *= -1
    m, d = env.model, env.data
    lens = []
    for s in range(seeds):
        obs, _ = env.reset(seed=500 + s)
        t, done = 0, False
        while not done:
            a = act(obs)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            t += 1
            if flip == () and s == 0 and (t % 10 == 0 or done):
                w, x, y, z = d.qpos[3:7]
                pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
                roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
                feet = np.mean([d.xpos[b] for b in env.foot_bodies], 0)
                com = d.subtree_com[1] - feet
                load = np.abs(d.actuator_force[env.pol_act]) / np.maximum(m.actuator_forcerange[env.pol_act, 1], 1e-6)
                print(f"  t {t / 50:5.2f}s pitch {pitch:+6.1f} roll {roll:+6.1f}  CoM-feet x {com[0] * 100:+5.1f} y {com[1] * 100:+5.1f} cm"
                      f"  act hipP {a[0]:+.2f}/{a[6]:+.2f} knee {a[3]:+.2f}/{a[9]:+.2f} ankP {a[4]:+.2f}/{a[10]:+.2f}"
                      f" ankR {a[5]:+.2f}/{a[11]:+.2f}  maxload {NAMES[int(load.argmax())]} {load.max():.0%}", flush=True)
        lens.append(t / 50)
    return lens


if __name__ == "__main__":
    run = sys.argv[1]
    print("1) foot rotation axis per +0.15 rad of each canonical ankle joint (world x fwd, y left, z up)")
    ref, ap = foot_rot("asimov"), foot_rot("apollo")
    for k in ref:
        ok = "OK" if np.dot(ref[k], ap[k]) > 0.5 else "MISMATCH"
        print(f"  {k:18s} asimov {np.round(ref[k], 2)}  apollo {np.round(ap[k], 2)}  {ok}", flush=True)
    print("\n2) policy on, Apollo exact body, no pushes (seed 500 traced, 3 episodes)")
    print("  survived:", trace(run))
    for name, fl in (("ankle pitch flipped", (4, 10)), ("ankle roll flipped", (5, 11))):
        print(f"\n3) test: {name}: survived", trace(run, fl), flush=True)
