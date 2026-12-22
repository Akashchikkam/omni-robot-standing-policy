"""§5.87 WHY does a robot fall while stepping in place? One robot, 5 starts, 2 s standing + up to 8 s stepping.
A) no support: which way it goes first, how far the CoM is from its sway, motors at their limit, commands at their limit.
B) the same with ONE kind of help at a time (parts of the harness, or an easier / stronger setup): what keeps it up?
    .venv/bin/python -u scripts/diag/why_fall.py runs/ppo_step_v3 asimov"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
robot, N, SECS = sys.argv[2], 5, 8
JN = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]


def parts(e, keep):
    """Harness with only the named parts: z (height), roll, pitch (upright), side, fore (CoM over the feet)."""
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
        x[5] *= len(keep) == 5
    e._apply_harness = f


def go(keep=(), bend=1.0, motor=1.0, table=True, trace=False):
    e = make(robot, cfg, 1.0 if keep else 0.0)
    e.init_noise = 0.02
    if keep:
        parts(e, keep)
    if bend != 1.0:
        e.STEP_BEND = e.STEP_BEND * bend
    if not table:
        e.set_step_motion(False)
    if motor != 1.0:
        e.model.actuator_forcerange[:] *= motor
        e._nominal["force"][:] *= motor
    up, tr = [], []
    for seed in range(N):
        e.set_command([0, 0, 0], stepping=False)
        obs, t, term, prev, row = e.reset(seed=seed)[0], 0, False, None, []
        e.max_steps = 10 ** 6
        while t < (2 + SECS) * 50 and not term:
            if t == 100:
                e.set_command([0, 0, 0], stepping=True)
            a = act(obs)
            obs, _, term, _, _ = e.step(a)
            t += 1
            if trace:
                d, R = e.data, e.data.xmat[1].reshape(3, 3)
                h = R[:2, 0] / (np.hypot(*R[:2, 0]) + 1e-9)
                com = d.subtree_com[1][:2].copy()
                v = (com - prev) * 50 if prev is not None else np.zeros(2)
                prev = com
                o, w0 = e._com_offset() - e._com_ref, np.sqrt(9.81 / e.pelvis_z0)
                vx, vy = v @ h, v @ np.array([-h[1], h[0]])
                lim = np.maximum(np.abs(e.model.actuator_forcerange[e.pol_act]).max(1), 1e-9)
                if t > 100:
                    row.append(dict(t=(t - 100) / 50, x=o[0], y=o[1], cx=o[0] + vx / w0, cy=o[1] + vy / w0, want=e.sway()[0],
                                    lean_f=np.degrees(np.arcsin(np.clip(R[:2, 2] @ h, -1, 1))),
                                    lean_l=np.degrees(np.arcsin(np.clip(R[:2, 2] @ np.array([-h[1], h[0]]), -1, 1))),
                                    sat=np.abs(d.actuator_force[e.pol_act]) > 0.95 * lim, lim=np.abs(a) >= 0.98 * np.minimum(e.limit_vec, e.action_limit),
                                    act=np.array(a)))
        up.append(max(0.0, t / 50 - 2) if term else SECS)
        if trace:
            tr.append((term, row))
    return up, tr, e


def say(name, up):
    print(f"{robot:9s} {name:38s} up {np.mean(up):4.1f} s of {SECS} | no fall {sum(u >= SECS for u in up)}/{N}", flush=True)


up, tr, e = go(trace=True)
say("no support", up)
half = 50 * abs(e.data.xpos[e.foot_bodies[0]][1] - e.data.xpos[e.foot_bodies[1]][1])
L = 100 * e.pelvis_z0
for k, (fell, row) in enumerate(tr):
    if not row:
        print(f"   {robot} start {k}: fell while standing"); continue
    # first moment the balance point (CoM + speed) is clearly outside: 12 % of L fore / aft, 1.3 half-widths sideways
    fx = next((r for r in row if abs(r["cx"]) * 100 > 0.12 * L), None)
    fy = next((r for r in row if abs(r["cy"]) * 100 > 1.3 * half), None)
    say_ = lambda r, k_, a, b: "never" if r is None else f"{r['t']:.1f} s ({a if r[k_] > 0 else b})"
    end = row[-1]
    print(f"   {robot} start {k}: out FORE/AFT {say_(fx, 'cx', 'forward', 'back')} | out SIDEWAYS {say_(fy, 'cy', 'left', 'right')} | "
          f"at the end leaning fwd {end['lean_f']:+.0f} left {end['lean_l']:+.0f} deg | " + ("FELL" if fell else "stayed up"), flush=True)
rows = [r for f, row in tr for r in (row[:-15] if f else row)]          # without the last 0.3 s of a fall
if rows:
    g = lambda k_: np.array([r[k_] for r in rows])
    sat, lim = np.mean([r["sat"] for r in rows], 0), np.mean([r["lim"] for r in rows], 0)
    pick = lambda v: ", ".join(f"{JN[j]} {50 * (v[j] + v[j + 6]):.0f}%" + "" for j in range(6) if 50 * (v[j] + v[j + 6]) >= 5) or "none"
    print(f"   {robot} before the fall: CoM off its sway by {100 * np.mean(np.abs(g('y') - g('want'))):.1f} cm sideways (sway size {100 * np.abs(g('want')).max():.1f}, half stance {half:.0f}), "
          f"{100 * np.mean(g('x')):+.1f} cm fore/aft on average | motors at limit: {pick(sat)} | commands at limit: {pick(lim)}", flush=True)
for name, kw in (("+ front-back help (pitch + push)", dict(keep=("pitch", "fore"))), ("+ left-right help (roll + push)", dict(keep=("roll", "side"))),
                 ("+ only holds the trunk upright", dict(keep=("roll", "pitch"))), ("+ only keeps the CoM over the feet", dict(keep=("side", "fore"))),
                 ("+ only holds the height", dict(keep=("z",))), ("+ full support", dict(keep=("z", "roll", "pitch", "side", "fore"))),
                 ("no support, half the knee bend", dict(bend=0.5)), ("no support, motors 3x stronger", dict(motor=3.0)),
                 ("no support, step table off", dict(table=False))):
    say(name, go(**kw)[0])
