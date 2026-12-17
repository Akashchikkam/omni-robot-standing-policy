"""Walking test (§5.77): each robot gets one command at a time for 8 s from standing: stand, forward slow / fast,
sideways, turn (body units, so the same effort for every size: forward 0.1 = 0.31 m/s on a 1 m robot). Reports the
speed it reached (mean of the last 5 s) vs asked, falls, steps per second, worst foot tilt on the ground (median).
    .venv/bin/python -u scripts/diag/walk_check.py runs/X [robots]
"""
import multiprocessing as mp
import sys

import numpy as np

ROBOTS = ("asimov", "g1fast", "h1", "n1", "apollo", "r1", "t1", "op3", "adam_lite", "h1_2", "h2")
CMDS = (("stand", (0, 0, 0)), ("fwd 0.1", (0.1, 0, 0)), ("fwd 0.2", (0.2, 0, 0)), ("side 0.05", (0, 0.05, 0)), ("turn 0.3", (0, 0, 0.3)))


def check(job):
    run, robot = job
    sys.path.insert(0, ".")
    from policy import load_policy
    from stand_env import AsimovStandEnv
    act, _, cfg = load_policy(run)
    a = cfg["args"]
    e = AsimovStandEnv(task="recover9", push_prob=0.0, init_noise=0.0, action_limit=cfg["action_limit"], robot=robot,
                       history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=cfg["priv"],
                       joint_limits=cfg["joint_limits"])
    e.set_stance({robot: e.ideal_stance()})
    e.set_angle_language(True)
    if a.get("foot_level"):
        e.set_foot_level(a["foot_level"], 0.5, bool(a.get("foot_level_roll")))
    e.set_walk(True, clock=bool(a.get("walk_clock")))
    out = []
    for name, cmd in CMDS:
        e.set_command(cmd)
        obs = e.reset(seed=0)[0]
        vs, tilts, lands, prev, fell = [], [], 0, None, None
        for t in range(400):
            obs, _, term, _, _ = e.step(act(obs))
            c = e._foot_contacts()
            if prev is not None:
                lands += int(np.sum(c & ~prev))
            prev = c
            if t >= 150:
                vs.append(e._body_velocity())
                for b, n, on in zip(e.foot_bodies, e._sole_n, c):
                    if on:
                        tilts.append(np.degrees(np.arccos(np.clip((e.data.xmat[b].reshape(3, 3) @ n)[2], -1, 1))))
            if term:
                fell = (t + 1) * 0.02
                break
        v = np.mean(vs, 0) if vs else np.full(3, np.nan)
        k = int(np.argmax(np.abs(cmd))) if any(cmd) else 0
        got = v[k] if vs else float("nan")
        out.append(f"{name}: " + (f"FELL {fell:.1f}s" if fell else f"{got:+.2f}/{cmd[k]:+.2f}") + f" {lands / 8:.1f} st/s"
                   + (f" tilt {np.median(tilts):.0f}d" if tilts else ""))
    return f"{robot:9s} " + " | ".join(out)


if __name__ == "__main__":
    run = sys.argv[1]
    pos = [x for x in sys.argv[2:] if not x.startswith("--")]
    robots = pos[0].split(",") if pos else ROBOTS
    with mp.get_context("spawn").Pool(6) as pool:
        for line in pool.imap(check, [(run, r) for r in robots]):
            print(line, flush=True)
