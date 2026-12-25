"""§5.94 Why does a robot fall after the lift (v7)? 5 starts, 2 s standing + up to 6 s stepping, no noise. Parts:
  robot:when  the checkpoints of the run, and how much harness it needs    robot:how  how it falls, and which one help saves it
    .venv/bin/python -u scripts/diag/why_v7.py runs/ppo_step_v7 n1:when"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

run = sys.argv[1]
robot, part = sys.argv[2].split(":")
act7, _, cfg = load_policy(run)
N, SECS = 5, 6


def parts(e, keep):
    full = type(e)._apply_harness

    def f():
        full(e)
        x, R = e.data.xfrc_applied[1], e.data.xmat[1].reshape(3, 3)
        a = R[:2, 0] / (np.hypot(*R[:2, 0]) + 1e-9)
        b = np.array([-a[1], a[0]])
        F, T = x[:2].copy(), x[3:5].copy()
        x[:2] = a * (F @ a) * ("fore" in keep) + b * (F @ b) * ("side" in keep)
        x[2] *= "z" in keep
        x[3:5] = a * (T @ a) * ("roll" in keep) + b * (T @ b) * ("pitch" in keep)
        x[5] = 0.0
    e._apply_harness = f


def go(act, H=0.0, keep=None, trace=False, motor=1.0):
    e = make(robot, cfg, H)
    e.init_noise = 0.02
    if keep:
        parts(e, keep)
    if motor != 1.0:
        e.model.actuator_forcerange[:] *= motor
        e._nominal["force"][:] *= motor
    up, made, asked, tr = [], 0, 0, []
    for seed in range(N):
        e.set_command([0, 0, 0], stepping=False)
        obs, t, term, row = e.reset(seed=seed)[0], 0, False, []
        e.max_steps = 10 ** 6
        while t < (2 + SECS) * 50 and not term:
            if t == 100:
                e.set_command([0, 0, 0], stepping=True)
            a = np.array(act(obs), np.float32)
            if trace and t >= 100:
                d, R = e.data, e.data.xmat[1].reshape(3, 3)
                h = R[:2, 0] / (np.hypot(*R[:2, 0]) + 1e-9)
                s = np.array([-h[1], h[0]])
                lim = np.maximum(np.abs(e.model.actuator_forcerange[e.pol_act]).max(1), 1e-9)
                feet = np.array([d.xpos[b][:2] for b in e.foot_bodies])
                bal = e._balance_side()                      # calls subtreeVel, so linvel below is fresh
                o = e._com_offset() - e._com_ref
                row.append((t / 50 - 2, 1 if e._swing()[0] else -1 if e._swing()[1] else 0, 100 * bal, 100 * (o[0] + d.subtree_linvel[1][:2] @ h / np.sqrt(9.81 / e.pelvis_z0)),
                            100 * abs((feet[0] - feet[1]) @ s), np.degrees(np.arcsin(np.clip(R[:2, 2] @ h, -1, 1))), np.degrees(np.arcsin(np.clip(R[:2, 2] @ s, -1, 1))),
                            100 * d.qpos[2] / e.pelvis_z0) + tuple((np.abs(d.actuator_force[e.pol_act]) > 0.95 * lim).astype(float)) + tuple((np.abs(a) >= 0.98 * np.minimum(e.limit_vec, e.action_limit)).astype(float)))
            obs, _, term, _, _ = e.step(a); t += 1
        if t > 100:
            up.append(t / 50 - 2 if term else SECS); made += e._steps_made; asked += e._steps_asked
            tr.append((term, np.array(row)))
    return up, made, asked, tr


def say(name, r):
    print(f"{robot:6s} {name:38s} up {np.mean(r[0]):4.1f} of {SECS} s | whole {sum(u >= SECS for u in r[0])}/{len(r[0])} | steps {r[1]}/{r[2]}", flush=True)


if part == "when":
    for c in ("runs/ppo_step_v5", run + "/ckpt_00500000", run + "/ckpt_01000000", run + "/ckpt_01500000", run):
        say(c.replace("runs/ppo_", "") + " no support", go(load_policy(c)[0]))
    for H in (0.1, 0.25, 0.4):
        say(f"v7 with harness {H}", go(act7, H))
else:
    r = go(act7, trace=True)
    say("v7 no support", r)
    J = ["hipP", "hipR", "hipY", "knee", "ankP", "ankR"]
    for k, (fell, x) in enumerate(r[3]):
        x0, end = x[0], x[-1]
        lifts = [i for i in range(1, len(x)) if x[i, 1] and x[i, 1] != x[i - 1, 1]]
        s = " ".join(f"[{'L' if x[i, 1] > 0 else 'R'} {x[i, 0]:.1f}s side {-x[i, 1] * x[i, 2]:+.0f} fore {x[i, 3]:+.0f} width {x[i, 4]:.0f}]" for i in lifts[:7])
        print(f"   {robot} start {k}: stand width {x0[4]:.0f} cm | lifts (balance cm toward standing foot, fore / aft, foot distance): {s} | "
              f"end: lean fwd {end[5]:+.0f} left {end[6]:+.0f}, height {end[7]:.0f} % {'FELL' if fell else 'up'}", flush=True)
    X = np.concatenate([x[:-15] if f else x for f, x in r[3]])
    f = lambda c: ", ".join(f"{J[j]} {50 * (X[:, c + j].mean() + X[:, c + j + 6].mean()):.0f}%" for j in range(6) if 50 * (X[:, c + j].mean() + X[:, c + j + 6].mean()) >= 4) or "none"
    print(f"   {robot} before the fall: motors at limit: {f(8)} | commands at limit: {f(21)}", flush=True)
    for name, keep in (("help: left-right push", ("side",)), ("help: front-back push", ("fore",)), ("help: upright left-right", ("roll",)),
                       ("help: upright front-back", ("pitch",)), ("help: height", ("z",))):
        say(name, go(act7, 1.0, keep))
    say("motors 3x stronger, no support", go(act7, motor=3.0))
