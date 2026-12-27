"""§5.109 Why do some robots fall at the 2nd step backward? Changes one thing at a time; 3 starts, 8 s at -0.025 (no support unless said).
    .venv/bin/python -u scripts/diag/back_falls.py runs/ppo_walk_v9 h2"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
r = sys.argv[2]
CASES = {"as trained": {}, "step in place": dict(V=0.0), "in place 3 s, then back": dict(first=150), "forward 0.1 for 3 s, then back": dict(first=150, V0=0.1), "formula 100 %": dict(formula=1.0),
         "no step toward the fall": dict(catch=0.0), "no land-wide": dict(land=0.0), "support 0.1": dict(h=0.1)}
for name, c in CASES.items():
    e = make(r, cfg, c.get("h", 0.0))
    e.init_noise = 0.02
    if "formula" in c: e.set_formula(c["formula"])
    if "catch" in c: e.set_catch(c["catch"])
    if "land" in c: e.land_wide = c["land"]
    T, D = [], []
    for s in range(3):
        e.set_command([0, 0, 0], stepping=False)
        o, e.max_steps = e.reset(seed=1000 + s)[0], 10 ** 6
        first = c.get("first", 0)
        for t in range(500 + first):
            if t == 100: e.set_command([c.get("V0", 0.0) if first else c.get("V", -0.025), 0, 0], stepping=True)
            if first and t == 100 + first: e.set_command([-0.025, 0, 0], stepping=True)
            o, _, term, _, _ = e.step(np.array(act(o), np.float32))
            if term: break
        g = e._gravity_in_base()
        T.append((t + 1 - 100 - first) / 50)
        D.append(("" if not term else ("forward" if g[0] > 0 else "back") if abs(g[0]) > abs(g[1]) else ("left" if g[1] > 0 else "right")) + (f" ph {e.phase:.2f}" if term else "up"))
    print(f"{r:7s} {name:31s} s after the order: {T}  {D}", flush=True)
