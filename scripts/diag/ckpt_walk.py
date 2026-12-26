"""§5.104 How walking changed during a run: each checkpoint, no support, 3 starts, stand 2 s + 6 s at speed 0 and at 0.1 (body units).
Prints speed reached at 0 / at 0.1 (body units), seconds up, steps.    .venv/bin/python -u scripts/diag/ckpt_walk.py runs/ppo_walk_v6/ckpt_02000000 asimov,h1"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
for r in sys.argv[2].split(","):
    e, out = make(r, cfg, 0.0), []
    e.init_noise = 0.02
    for V in (0.0, 0.1):
        up, vs, m, a = [], [], 0, 0
        for s in range(3):
            e.set_command([0, 0, 0], stepping=False)
            o, e.max_steps = e.reset(seed=s)[0], 10 ** 6
            for t in range(400):
                if t == 100:
                    e.set_command([V, 0, 0], stepping=True)
                o, _, term, _, _ = e.step(np.array(act(o), np.float32))
                if t >= 150:
                    vs.append(e._body_velocity()[0])
                if term:
                    break
            up.append((t + 1) / 50 - 2); m += e._steps_made; a += e._steps_asked
        out.append(f"at {V:g}: speed {np.mean(vs) if vs else 0:+.3f}, up {np.mean(up):.1f} of 6 s, steps {m:2d}/{a:2d}")
    print(f"{r:10s} {'/'.join(Path(sys.argv[1]).parts[-2:]):28s} | " + " | ".join(out), flush=True)
