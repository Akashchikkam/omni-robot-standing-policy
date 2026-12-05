"""What is the feet "slide" really?  Diagnostic only (training robots, d=0 bodies, no shoves).

The behaviour "slide" sums how far each foot BODY ORIGIN (at the ankle, a few cm above the sole) moves sideways while
that foot touches the floor. That number grows if the sole really slips, but also if the foot only rocks/vibrates on
the spot. This separates the two, per robot:
  sole slip   : sideways travel of the sole contact spheres that are touching the floor (real slipping)
  origin slide: the behaviour number (ankle point)
  rocking     : summed change of the foot tilt angle while in contact (deg)
  contact flips: how often a foot goes floor -> air -> floor
  action jitter: mean |a_t - a_{t-1}| of the leg actions, and the share of action power above 5 Hz
  pelvis drift: net pelvis travel

    .venv/bin/python -u diagnose_feet.py runs/ppo_formula_v2_backup 2>&1 | tee logs/diagnose_feet.log
"""
import argparse

import numpy as np
import torch

from policy import load_policy
from stand_env import AsimovStandEnv

BASES = ["asimov", "g1fast", "h1", "n1", "berkeley", "apollo"]


def foot_tilt(d, b):
    z = d.xmat[b].reshape(3, 3)[:, 2]
    return np.degrees(np.arccos(np.clip(z[2], -1, 1)))


def run(env, act, seed, seconds):
    obs, _ = env.reset(seed=seed)
    m, d = env.model, env.data
    floor = env.floor_id
    sole_prev = {}
    tilt_prev = [foot_tilt(d, b) for b in env.foot_bodies]
    origin_prev = np.array([d.xpos[b][:2] for b in env.foot_bodies])
    c_prev = env._foot_contacts()
    st = dict(sole=0.0, origin=0.0, rock=0.0, flips=0, steps=0)
    acts = []
    p0 = d.qpos[0:2].copy()
    done, info = False, {}
    while not done:
        a = act(obs)
        acts.append(np.asarray(a, float).copy())
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
        st["steps"] += 1
        # sole spheres touching the floor this step
        touching = set()
        for k in range(d.ncon):
            con = d.contact[k]
            g = con.geom2 if con.geom1 == floor else con.geom1 if con.geom2 == floor else None
            if g is not None and (g in env.foot_geoms[0] or g in env.foot_geoms[1]):
                touching.add(g)
        for g in touching:
            if g in sole_prev:
                st["sole"] += float(np.linalg.norm(d.geom_xpos[g][:2] - sole_prev[g]))
        sole_prev = {g: d.geom_xpos[g][:2].copy() for g in touching}
        c = env._foot_contacts()
        origin = np.array([d.xpos[b][:2] for b in env.foot_bodies])
        tilt = [foot_tilt(d, b) for b in env.foot_bodies]
        for s in (0, 1):
            if c[s]:
                st["origin"] += float(np.linalg.norm(origin[s] - origin_prev[s]))
                st["rock"] += abs(tilt[s] - tilt_prev[s])
            if c[s] and not c_prev[s]:
                st["flips"] += 1
        origin_prev, tilt_prev, c_prev = origin, tilt, c
    A = np.array(acts)[:, :12]
    jitter = float(np.mean(np.abs(np.diff(A, axis=0)))) if len(A) > 1 else 0.0
    if len(A) > 64:
        F = np.abs(np.fft.rfft(A - A.mean(0), axis=0)) ** 2
        f = np.fft.rfftfreq(len(A), d=0.02)
        hi = float(F[f > 5.0].sum() / max(F[1:].sum(), 1e-12))
    else:
        hi = float("nan")
    secs = st["steps"] * 0.02
    return dict(secs=secs, fell=bool(info.get("fell")), sole=st["sole"] / secs * 40, origin=st["origin"] / secs * 40,
                rock=st["rock"] / secs * 40, flips=st["flips"] / secs * 40, jitter=jitter, hi=hi,
                drift=float(np.linalg.norm(d.qpos[0:2] - p0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--pool", default="bodies/pool_f1")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=40.0)
    args = ap.parse_args()
    torch.set_num_threads(1)
    act, _, cfg = load_policy(args.run)
    print(f"policy {args.run}, standing still, {args.episodes} x {args.seconds:.0f} s, robot as built (d=0)\n"
          "all per-40 s numbers (scaled up if the robot fell earlier)", flush=True)
    print(f"{'robot':9s} {'stood':>6s} {'secs':>5s} | {'origin slide':>12s} {'sole slip':>10s} {'rocking':>9s} "
          f"{'contact flips':>13s} | {'action jitter':>13s} {'power >5 Hz':>11s} | {'drift':>6s}", flush=True)
    for base in BASES:
        env = AsimovStandEnv(robot="asimov", history=cfg["history"], history_stride=cfg["history_stride"],
                             feel=cfg["feel"], priv=False, joint_limits=None, action_limit=cfg["action_limit"],
                             task="recover7", push_prob=0.0)
        env.set_body_pool(args.pool, [base], 1)
        env.set_beta({base: 0.0})
        env.set_episode_seconds(args.seconds)
        env.set_push(0.0, 0.6)
        rs = [run(env, act, 700 + ep, args.seconds) for ep in range(args.episodes)]
        mean = lambda k: np.mean([r[k] for r in rs])
        print(f"{base:9s} {sum(not r['fell'] for r in rs):3d}/{len(rs):<2d} {mean('secs'):5.1f} | "
              f"{mean('origin') * 100:9.0f} cm {mean('sole') * 100:7.0f} cm {mean('rock'):6.0f} deg "
              f"{mean('flips'):13.0f} | {mean('jitter'):13.3f} {mean('hi'):10.0%} | {mean('drift') * 100:3.0f} cm",
              flush=True)


if __name__ == "__main__":
    main()
