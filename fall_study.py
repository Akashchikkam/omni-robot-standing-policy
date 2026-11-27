"""Study HOW a policy falls: which pushes knock it over, whether it steps, which motors max out.

    .venv/bin/python fall_study.py runs/student_v3_backup --robots asimov g1 h1 --push 1.4 --episodes 60

For every push it records the direction in the robot's own frame (front = pushed toward where it faces), and whether
the robot fell within 2 s. For every fall it records: time from the last push, foot lift-offs (steps) in between,
which way it toppled, what ended the episode (pelvis too low vs too tilted), and which motors were at their torque limit.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import mujoco
import numpy as np

import scene
from policy import load_policy
from stand_env import AsimovStandEnv

JOINTS = [j.replace("_joint", "") for j in scene.POLICY_JOINTS]
SECTORS = ["front", "left", "back", "right"]       # direction of the push, robot frame


def sector(vec_body):
    ang = np.degrees(np.arctan2(vec_body[1], vec_body[0])) % 360
    return SECTORS[int(((ang + 45) % 360) // 90)]


def yaw_of(d):
    w, x, y, z = d.qpos[3:7]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def to_body(vec_world, yaw):
    c, s = np.cos(-yaw), np.sin(-yaw)
    return np.array([c * vec_world[0] - s * vec_world[1], s * vec_world[0] + c * vec_world[1]])


def study(run, robot, push, episodes, seed0, push_prob):
    act, _, cfg = load_policy(run)
    kw = dict(history=cfg.get("history", 1), history_stride=cfg.get("history_stride", 1),
              feel=cfg.get("feel", False), priv=cfg.get("priv", False), joint_limits=cfg.get("joint_limits"))
    env = AsimovStandEnv(robot=robot, push_prob=push_prob, push_speed=push,
                         action_limit=cfg.get("action_limit", 1.0), **kw)
    m = env.model
    lim = np.abs(m.actuator_forcerange[env.pol_act, 1])
    pushes, falls, sat_all = [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed0 + ep)
        d = env.data
        hist = []                                   # per-step: yaw, contacts, saturation
        done, info = False, {}
        while not done:
            obs, _, term, trunc, info = env.step(act(obs))
            done = term or trunc
            sat = (np.abs(d.actuator_force[env.pol_act]) >= 0.97 * lim) & (env.valid > 0)
            hist.append((yaw_of(d), env._foot_contacts().copy(), sat))
            sat_all.append(sat)
        fell, end = bool(info.get("fell")), env.steps
        for (t, dv) in env.push_log:
            yaw = hist[min(t, len(hist) - 1)][0]
            body = to_body(dv, yaw)
            pushes.append(dict(sector=sector(body), speed=float(np.linalg.norm(dv)),
                               fell_after=fell and 0 <= end - t <= 100))
        if fell:
            g = env._gravity_in_base()              # gravity in pelvis frame; tipping direction = -g_xy
            tip = sector(-g[:2])
            last = [p for p in env.push_log if p[0] <= end]
            t0 = last[-1][0] if last else 0
            win = hist[t0:end]
            liftoffs = sum(int(a and not b) for i in range(1, len(win))
                           for a, b in zip(win[i - 1][1], win[i][1]))
            sat_share = np.mean([h[2] for h in win], axis=0) if win else np.zeros(len(JOINTS))
            falls.append(dict(
                dt=(end - t0) * 0.02,
                push_sector=sector(to_body(last[-1][1], win[0][0])) if last and win else "none",
                tip=tip, liftoffs=liftoffs,
                cause="pelvis low" if d.qpos[2] < 0.645 * env.pelvis_z0 else "tilt",
                yaw_change=float(np.degrees(abs(np.angle(np.exp(1j * (win[-1][0] - win[0][0])))))) if win else 0.0,
                sat=sat_share))
    return pushes, falls, np.array(sat_all)


def report(robot, pushes, falls, sat_all, episodes):
    print(f"\n=== {robot}: {len(falls)}/{episodes} episodes ended in a fall; {len(pushes)} pushes")
    by = defaultdict(list)
    for p in pushes:
        by[p["sector"]].append(p["fell_after"])
    print("  fall rate within 2 s of a push, by push direction (robot frame):")
    print("   " + "  ".join(f"{s:>5}: {100 * np.mean(by[s]):4.0f}% (n={len(by[s])})" for s in SECTORS if by[s]))
    if not falls:
        return {}
    dts = np.array([f["dt"] for f in falls])
    lo = np.array([f["liftoffs"] for f in falls])
    print(f"  time from last push to fall: median {np.median(dts):.2f} s (25–75%: {np.percentile(dts,25):.2f}–{np.percentile(dts,75):.2f})")
    print(f"  foot lift-offs between push and fall: none {np.mean(lo == 0)*100:.0f}%, 1 {np.mean(lo == 1)*100:.0f}%, "
          f"2+ {np.mean(lo >= 2)*100:.0f}%  (mean {lo.mean():.1f})")
    print("  pushed from → toppled toward:", dict(Counter((f['push_sector'], f['tip']) for f in falls).most_common(5)))
    print("  ended by:", dict(Counter(f["cause"] for f in falls)),
          f"| median twist during fall {np.median([f['yaw_change'] for f in falls]):.0f}°")
    fs = np.mean([f["sat"] for f in falls], axis=0)
    base = sat_all.mean(0)
    top = np.argsort(-fs)[:4]
    print("  motors at torque limit, push→fall window (vs whole episodes):",
          ", ".join(f"{JOINTS[i]} {fs[i]*100:.0f}% ({base[i]*100:.0f}%)" for i in top))
    return dict(falls=len(falls), median_dt=float(np.median(dts)), no_step=float(np.mean(lo == 0)),
                mean_liftoffs=float(lo.mean()),
                fall_rate_by_dir={s: float(np.mean(by[s])) for s in SECTORS if by[s]},
                top_saturated={JOINTS[i]: float(fs[i]) for i in top})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--robots", nargs="+", default=["asimov", "g1", "h1"])
    ap.add_argument("--push", type=float, default=1.4)
    ap.add_argument("--push-prob", type=float, default=0.015)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--seed0", type=int, default=7000)
    args = ap.parse_args()
    print(f"policy {args.run}, pushes up to {args.push} m/s (each push = U(0.3,1) x max), prob {args.push_prob}/step")
    summary = {}
    for r in args.robots:
        pushes, falls, sat_all = study(args.run, r, args.push, args.episodes, args.seed0, args.push_prob)
        summary[r] = report(r, pushes, falls, sat_all, args.episodes)
    out = Path("evals/falls"); out.mkdir(parents=True, exist_ok=True)
    (out / f"{Path(args.run).name}_push{args.push}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
