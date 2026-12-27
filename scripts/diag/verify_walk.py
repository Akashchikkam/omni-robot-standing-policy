"""Verify a walking policy on NEW random starts (seeds 1000+, never used to pick a checkpoint). No support, 2 s standing + 8 s walking.
Passed = no fall, more than 60 % of the asked steps, at least half of the asked distance. Also runs with the policy switched off.
    .venv/bin/python -u scripts/diag/verify_walk.py runs/ppo_walk_v6_best h2,op3 [starts] [speeds, e.g. -0.05,-0.1 = backward] [seconds, 8]"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 10
SPEEDS = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0.05, 0.1]
SECS = float(sys.argv[5]) if len(sys.argv) > 5 else 8


def run(e, V, seed, on=True):
    e.set_command([0, 0, 0], stepping=False)
    o, e.max_steps = e.reset(seed=seed)[0], 10 ** 6
    start = e.data.qpos[:2].copy()
    for t in range(100 + int(SECS * 50)):
        if t == 100:
            e.set_command([V, 0, 0], stepping=True); start = e.data.qpos[:2].copy()
        a = np.array(act(o), np.float32)
        o, _, term, _, _ = e.step(a if on else np.zeros_like(a))
        if term:
            break
    x, y = e.data.qpos[:2] - start
    asked = V * np.sqrt(9.81 * e.pelvis_z0) * SECS
    ok = not term and e._steps_made > 0.6 * e._steps_asked and x / asked >= 0.5
    return ok, not term, (t + 1) / 50, x, abs(y), e._steps_made, e._steps_asked, asked


for r in sys.argv[2].split(","):
    e, out = make(r, cfg, 0.0), []
    e.init_noise = 0.02
    for V in SPEEDS:
        R = [run(e, V, 1000 + s) for s in range(N)]
        c = list(zip(*R))
        out.append(f"at {V:g}: passed {sum(c[0]):2d}/{N}, stayed up {sum(c[1]):2d}/{N}, forward {np.mean(c[3]):.2f} of {c[7][0]:.2f} m, sideways {np.mean(c[4]):.2f} m, steps {sum(c[5])}/{sum(c[6])}" + ("" if all(c[1]) else f", fell after {[round(s - 2, 1) for s, up in zip(c[2], c[1]) if not up]} s"))
    if len(sys.argv) > 4:
        print(f"{r:9s} | " + " | ".join(out), flush=True)
        continue
    off = [run(e, 0.1, 1000 + s, on=False) for s in range(3)]
    print(f"{r:9s} | " + " | ".join(out) + f" | policy OFF: stayed up {sum(x[1] for x in off)}/3, falls after {np.mean([x[2] for x in off]):.1f} s", flush=True)
