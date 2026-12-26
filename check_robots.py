"""Check a new-method run on real robots it never trained on (§5.61): each robot in its ideal stand pose computed from
its own model, no shoves, N starts x 10 s. Prints stood, mean time, sole tilt, hip/knee per leg.
    .venv/bin/python check_robots.py runs/X [robots]       (default: the 5 old training robots + the 6 unseen ones)
One process per robot, run in parallel."""
import json
import multiprocessing as mp
import sys

import numpy as np

ROBOTS = ("asimov", "g1fast", "h1", "n1", "apollo", "r1", "t1", "op3", "h1_2", "h2", "adam_lite")


def check(job):
    run, robot, starts = job
    sys.path.insert(0, ".")
    import scene
    from policy import load_policy
    from stand_env import AsimovStandEnv
    act, _, cfg = load_policy(run)
    a = cfg["args"]
    kw = dict(history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=cfg["priv"],
              joint_limits=cfg["joint_limits"])
    e = AsimovStandEnv(task="recover9", push_prob=0.0, init_noise=0.0, action_limit=cfg["action_limit"], robot=robot, **kw)
    if cfg.get("args", {}).get("body_setup"):
        e.set_body_setup(True)                      # §5.101
    e.set_stance({robot: e.ideal_stance()})
    if a.get("angle_language"):
        e.set_angle_language(True)
    if a.get("walk"):                                  # §5.77 walking policy: tested here with the 'stand' command
        e.set_walk(True, clock=bool(a.get("walk_clock")))
        e.set_command([0.0, 0.0, 0.0])
    if a.get("cmd_scale") or "--cmd-scale" in sys.argv:
        e.set_cmd_scale(True)
    if a.get("foot_level"):
        e.set_foot_level(a["foot_level"], float(str(a.get("foot_cap") or "0.5").split(":")[-1]), bool(a.get("foot_level_roll")))
    J = {j: [scene.POLICY_JOINTS.index(f"{s}_{j}_joint") for s in ("left", "right")] for j in ("hip_pitch", "knee")}
    canon = lambda q, i, k: np.degrees(e.sign[i] * q[e.pol_qadr[i]] * (1 if k == 0 else -1))
    secs, tilt, pose = [], [], []
    for seed in range(starts):
        obs = e.reset(seed=seed)[0]
        d = e.data
        for t in range(500):
            obs, _, term, _, _ = e.step(act(obs))
            if term:
                break
            if t >= 50:
                tilt.append(np.mean([np.degrees(np.arccos(np.clip((d.xmat[b].reshape(3, 3) @ n)[2], -1, 1)))
                                     for b, n in zip(e.foot_bodies, e._sole_n)]))
                pose.append([canon(d.qpos, i, k) for j in J for k, i in enumerate(J[j])])
        secs.append((t + 1) * 0.02)
    p = np.mean(pose, 0) if pose else np.full(4, np.nan)
    return (f"{robot:9s} stood {sum(s >= 10 for s in secs)}/{starts} (mean {np.mean(secs):4.1f} s) | sole tilt "
            f"{np.mean(tilt) if tilt else float('nan'):4.1f} deg | hip L {p[0]:+5.1f} R {p[1]:+5.1f} | knee L {p[2]:+5.1f} R {p[3]:+5.1f}")


if __name__ == "__main__":
    run = sys.argv[1]
    pos = [x for x in sys.argv[2:] if not x.startswith("--")]
    robots = pos[0].split(",") if pos else ROBOTS
    starts = int(next((x.split("=")[1] for x in sys.argv if x.startswith("--starts=")), 3))
    with mp.get_context("spawn").Pool(min(6, len(robots))) as pool:
        for line in pool.imap(check, [(run, r, starts) for r in robots]):
            print(line, flush=True)
