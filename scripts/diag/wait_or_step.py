"""§5.89 Does waiting pay as much as stepping? Mean reward per 0.02 s and its parts, 1 s after "step in place" starts, 6 s.
    .venv/bin/python scripts/diag/wait_or_step.py runs/ppo_step_v4 asimov"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
robot = sys.argv[2]
for name, H, pol in (("waits (policy, no support)", 0.0, True), ("steps (harness, legs alone)", 1.0, False), ("harness + policy", 1.0, True)):
    e = make(robot, cfg, H)
    e.set_command([0, 0, 0], stepping=not pol)
    obs, R, T, B, term = e.reset(seed=0)[0], [], [], [], False
    for t in range(450):
        if t == 100:
            e.set_command([0, 0, 0], stepping=True)
        obs, r, term, _, _ = e.step(act(obs) if pol else np.zeros(13, np.float32))
        if term:
            break
        if t >= 150:
            R.append(r); T.append(dict(e._walk_terms))
            if e._hold is not None:
                B.append(100 * e._balance_side() / e.sway()[0])
    m = {k: np.mean([x[k] for x in T]) for k in T[0]} if T else {}
    print(f"{robot:9s} {name:28s} reward {np.mean(R):5.2f} | " + " ".join(f"{k} {v:+.2f}" for k, v in m.items())
          + (f" | balance while waiting: {np.mean(B):.0f} % of the goal (best {np.max(B):.0f}, needs 70), waits {100 * len(B) / len(R):.0f} % of the time" if B else " | never waits") + f" | steps {e._steps_made}/{e._steps_asked}", flush=True)
