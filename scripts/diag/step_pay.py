"""§5.118 Is a better step paid more? The same policy with 25 / 50 / 100 % of the step formula (= smaller / bigger steps): worth per step (0 = lands where
it left, 1 = the asked place) next to the share of the asked speed.     .venv/bin/python -u scripts/diag/step_pay.py runs/ppo_walk_v16 n1"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1]); r = sys.argv[2]; e = make(r, cfg, 0.0); e.init_noise = 0.02; e.set_step_way(1.0); out = []
for name, cmd in (("forward", (.1, 0, 0)), ("back", (-.05, 0, 0)), ("left", (0, .04, 0)), ("turn", (0, 0, .15)), ("in place", (0, 0, 0))):
    cell = []
    for F in (.25, .5, 1.):
        e.set_formula(F); e.set_command([0, 0, 0], stepping=False); o = e.reset(seed=1000)[0]; e.max_steps = 10 ** 6; pay, n0, way = 0.0, 0, 0.0
        k = int(np.argmax(np.abs(cmd)))
        for t in range(350):
            if t == 100: e.set_command(cmd, stepping=True)
            o, _, term, _, _ = e.step(np.array(act(o), np.float32))
            if t == 150: n0 = e._steps_made
            if t >= 150: pay += e._walk_terms["stepway"]; way += e._body_velocity()[k] / 200
            if term: break
        cell.append("fell" if term else f"{pay / max(1, e._steps_made - n0):+.2f}" + (f" ({way / cmd[k]:.0%})" if cmd[k] else ""))
    out.append(f"{name}: " + " / ".join(cell))
print(f"{r:7s} | " + " | ".join(out), flush=True)
