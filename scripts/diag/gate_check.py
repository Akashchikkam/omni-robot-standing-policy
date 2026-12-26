"""§5.102 How much of the weight must be over one foot before the other lifts (WEIGHT_FIRST, 0.9 in training)? No training, no support, 3 starts,
stand 2 s + walk 6 s at 0.1.    .venv/bin/python -u scripts/diag/gate_check.py runs/ppo_walk_v5 h1,op3 [0.9,0.8,0.7]
A value "0.9-0.7" starts at 90 % and relaxes to 70 % over the 2nd quarter-stride of waiting (nothing changes for a robot that shifts in time)."""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
for r in sys.argv[2].split(","):
    for gate in (sys.argv[3] if len(sys.argv) > 3 else "0.9,0.8,0.7").split(","):
        e = make(r, cfg, 0.0)
        hi, lo = (float(x) for x in (gate.split("-") * 2)[:2])
        e.init_noise, e.WEIGHT_FIRST, up, g, m, a, wait, q = 0.02, hi, [], 0.0, 0, 0, 0, 0.25 * e.STRIDE_T * np.sqrt(e.pelvis_z0 / 9.81)
        for s in range(3):
            e.set_command([0, 0, 0], stepping=False)
            o, e.max_steps = e.reset(seed=s)[0], 10 ** 6
            for t in range(400):
                if t == 100:
                    e.set_command([0.1, 0, 0], stepping=True)
                wait = 0 if e._hold is None else wait + 0.02
                e.WEIGHT_FIRST = hi - (hi - lo) * float(np.clip((wait - q) / q, 0, 1))
                o, _, term, _, _ = e.step(np.array(act(o), np.float32))
                g += (t >= 100) * e._body_velocity()[0] * np.sqrt(9.81 * e.pelvis_z0) * 0.02 / 3
                if term:
                    break
            up.append((t + 1) / 50 - 2); m += e._steps_made; a += e._steps_asked
        print(f"{r:10s} lift at {gate:7s} | up {np.mean(up):.1f} of 6 s | steps {m:2d}/{a:2d} | went {g:+.2f} of {0.6 * np.sqrt(9.81 * e.pelvis_z0):.2f} m", flush=True)
