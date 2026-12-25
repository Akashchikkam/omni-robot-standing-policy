"""§5.92 Does the policy step by itself, or only when training noise pushes it over the lift point? No support, 4 starts,
2 s standing + 8 s stepping, with the training noise (std 0.2) and without.   .venv/bin/python scripts/diag/noise_steps.py runs/ppo_step_v6 n1"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
robot, rng = sys.argv[2], np.random.default_rng(0)
e = make(robot, cfg, 0.0)
e.init_noise = 0.02
for name, std in (("no noise (real use)", 0.0), ("training noise", 0.2)):
    first, last, bal, wait, step = [], [], [], [], []
    for seed in range(4):
        e.set_command([0, 0, 0], stepping=False)
        obs, t, term, lift = e.reset(seed=seed)[0], 0, False, None
        e.max_steps = 10 ** 6
        while t < 500 and not term:
            if t == 100:
                e.set_command([0, 0, 0], stepping=True)
            obs, r, term, _, _ = e.step(np.array(act(obs), np.float32) + std * rng.standard_normal(13).astype(np.float32)); t += 1
            if t > 101 and not term:
                if e._hold is None:
                    lift = lift or t
                    step.append(r)
                else:
                    wait.append(r)
                    if lift is None:
                        bal.append(100 * e._balance_side() / e.sway()[0])
        if lift:
            first.append((lift - 100) / 50); last.append((t - lift) / 50 if term else 99)
    print(f"{robot:7s} {name:20s} lifted a foot in {len(first)}/4 starts | shift before the first lift: mean {np.mean(bal) if bal else 0:.0f} % (needs 70) | "
          + (f"fell {np.mean([x for x in last if x < 99]):.1f} s after the first lift in {sum(x < 99 for x in last)} | " if any(x < 99 for x in last) else "")
          + f"pay per tick: waiting {np.mean(wait) if wait else 0:.2f}" + (f", lifting {np.mean(step):.2f}" if step else ""), flush=True)
