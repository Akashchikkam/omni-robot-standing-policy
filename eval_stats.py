"""Reliable evaluation: many episodes, confidence intervals, paired comparisons.

Every policy is tested on the SAME seeds (same initial state, same pushes, same body variation),
so differences between policies are paired — much less noisy than comparing independent runs.

    .venv/bin/python eval_stats.py runs/mixed3_v3_backup runs/student_v2_backup --robot h1 --episodes 50
    .venv/bin/python eval_stats.py runs/mixed3_v3_backup runs/student_v2_backup --robot h1 --vary 0.25

(run folders first; the first one is the baseline every other policy is compared against)

Writes per-episode results to evals/stats/<robot>[_varied25]__<policies>.csv and prints:
  mean survival ± 95% CI, falls (with 95% Wilson interval), and for each policy vs the FIRST one,
  the paired mean difference with a 95% CI ("better" / "worse" only if the CI excludes 0).
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from policy import load_policy
from stand_env import AsimovStandEnv


def run_episode(env, act, seed):
    obs, _ = env.reset(seed=seed)
    steps, done, info = 0, False, {}
    while not done:
        obs, _, term, trunc, info = env.step(act(obs))
        steps += 1
        done = term or trunc
    return steps * 0.02, bool(info.get("fell"))


def mean_ci(x):
    x = np.asarray(x, float)
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
    return x.mean(), half


def wilson(k, n):
    if n == 0:
        return float("nan"), float("nan")
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--robot", default="asimov")
    ap.add_argument("--vary", type=float, default=0.0, help="body variation, e.g. 0.25 (unseen range)")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--pushes", type=float, nargs="+", default=[0.6, 1.0, 1.4])
    ap.add_argument("--push-prob", type=float, default=0.015)
    ap.add_argument("--seed0", type=int, default=5000, help="seeds seed0..seed0+episodes-1 (fresh vs evaluate.py)")
    args = ap.parse_args()

    rand = ({"mass": args.vary, "kp": args.vary, "torque": args.vary, "friction": min(0.6, 2 * args.vary)}
            if args.vary else None)
    pols = []
    for r in args.runs:
        act, _, cfg = load_policy(r)
        kw = dict(history=cfg.get("history", 1), history_stride=cfg.get("history_stride", 1),
                  feel=cfg.get("feel", False), priv=cfg.get("priv", False), joint_limits=cfg.get("joint_limits"))
        pols.append((Path(r).name, act, cfg.get("action_limit", 1.0), kw))

    label = f"{args.robot}{'_varied%d' % round(args.vary * 100) if args.vary else ''}"
    out_dir = Path("evals/stats")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{label}__{'__'.join(n for n, *_ in pols)}.csv"
    rows, res = [], {}
    for push in args.pushes:
        for name, act, limit, kw in pols:
            env = AsimovStandEnv(robot=args.robot, push_prob=args.push_prob if push > 0 else 0.0,
                                 push_speed=push, action_limit=limit, randomize=rand, **kw)
            surv, fell = [], []
            for ep in range(args.episodes):
                s, f = run_episode(env, act, args.seed0 + ep)
                surv.append(s); fell.append(f)
                rows.append(dict(robot=label, push=push, policy=name, seed=args.seed0 + ep, survival=s, fell=int(f)))
            res[(push, name)] = (np.array(surv), np.array(fell))
        print(f"  done push {push} m/s", flush=True)

    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    base = pols[0][0]
    print(f"\nBody: {label}. {args.episodes} episodes per cell, same seeds for every policy. "
          f"Survival mean ± 95% CI (max 20 s); falls with 95% interval.\n")
    for push in args.pushes:
        print(f"push {push} m/s")
        for name, *_ in pols:
            s, f = res[(push, name)]
            m, h = mean_ci(s)
            lo, hi = wilson(int(f.sum()), len(f))
            line = f"  {name:<24} {m:5.1f} ± {h:3.1f} s   falls {int(f.sum()):>2}/{len(f)} ({lo*100:3.0f}–{hi*100:3.0f}%)"
            if name != base:
                d = s - res[(push, base)][0]
                dm, dh = mean_ci(d)
                verdict = "better" if dm - dh > 0 else "worse" if dm + dh < 0 else "no clear difference"
                line += f"   vs {base}: {dm:+5.1f} ± {dh:3.1f} s → {verdict}"
            print(line)
        print()
    print(f"per-episode results: {out}")


if __name__ == "__main__":
    main()
