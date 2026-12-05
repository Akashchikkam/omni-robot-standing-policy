"""Exam: compare policies on the unseen robots (R1, H1-2, H2) and the training robots, same seeds for every policy.

Standing still: 10 runs x 20 s, no shoves. Shoves: 20 runs x 20 s, random shoves at 0.6 m/s (1% chance per step).
Prints one line per robot as soon as it's done (robots run in parallel).

    .venv/bin/python -u exam_round3.py runs/one_student_v3_backup runs/ppo_omni_v1_backup
"""
import argparse
from multiprocessing import Pool

import numpy as np

UNSEEN = ["r1", "h1_2", "h2", "t1", "adam_lite", "op3"]       # robots.UNSEEN
TRAINED = ["asimov", "g1", "h1", "n1", "berkeley", "apollo"]


def run(job):
    robot, runs, quiet_n, push_n = job
    import torch
    torch.set_num_threads(1)
    from policy import load_policy
    from stand_env import AsimovStandEnv
    out, env = [], None
    for run_dir in runs:
        act, _, cfg = load_policy(run_dir)
        kw = dict(history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=False,
                  joint_limits=None, action_limit=cfg["action_limit"], task="recover")
        res = {}
        for mode, n, prob in (("still", quiet_n, 0.0), ("shove", push_n, 0.01)):
            if env is None:      # build the robot once (building is the slow, memory-hungry part)
                env = AsimovStandEnv(robot=robot, push_prob=prob, push_speed=0.6, **kw)
            env.set_push(prob, 0.6)
            secs, falls = [], 0
            for ep in range(n):
                obs, _ = env.reset(seed=500 + ep)
                done, t, info = False, 0, {}
                while not done:
                    obs, _, term, trunc, info = env.step(act(obs))
                    t += 1
                    done = term or trunc
                secs.append(t * 0.02)
                falls += bool(info.get("fell"))
            res[mode] = (n - falls, n, float(np.mean(secs)))
            name = run_dir.rstrip("/").split("/")[-1].replace("_backup", "")
            print(f"  ... {robot:10s} {name:15s} {mode:5s} stayed up {n - falls:2d}/{n}  ({np.mean(secs):4.1f}s)", flush=True)
        out.append(res)
    return robot, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--still", type=int, default=10)
    ap.add_argument("--shoves", type=int, default=20)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--trained-only", action="store_true", help="only the training robots (no unseen tests)")
    args = ap.parse_args()
    names = [r.rstrip("/").split("/")[-1].replace("_backup", "") for r in args.runs]
    print("stayed up / runs (mean seconds of 20)   policies: " + "  vs  ".join(names), flush=True)
    jobs = [(r, args.runs, args.still, args.shoves) for r in (TRAINED if args.trained_only else UNSEEN + TRAINED)]
    with Pool(args.procs) as pool:
        for robot, out in pool.imap_unordered(run, jobs):
            tag = "UNSEEN " if robot in UNSEEN else "trained"
            cells = []
            for res in out:
                s, p = res["still"], res["shove"]
                cells.append(f"still {s[0]:2d}/{s[1]} ({s[2]:4.1f}s)  shoves {p[0]:2d}/{p[1]} ({p[2]:4.1f}s)")
            print(f"{tag} {robot:10s} " + "   |   ".join(cells), flush=True)


if __name__ == "__main__":
    main()
