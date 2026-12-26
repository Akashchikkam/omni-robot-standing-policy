"""How a walking policy copes with real-robot flaws it was not trained on. Speed 0.1, new starts (seeds 2000+), 2 s standing + 8 s walking, no support.
Flaws as in realgap.py: motor commands 20 / 40 ms late; noisy joints and tilt + estimated (biased, noisy) body speed and height; both together.
    .venv/bin/python -u scripts/diag/walk_realgap.py runs/ppo_walk_v6_best h2,n1 [starts]"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 5
CASES = {"clean": (0, 0), "delay 20 ms": (1, 0), "delay 40 ms": (2, 0), "real sensors": (0, 1), "sensors + 20 ms": (1, 1)}
for r in sys.argv[2].split(","):
    e, out = make(r, cfg, 0.0), []
    e.init_noise = 0.02
    for name, (delay, sens) in CASES.items():
        up, ok, secs = 0, 0, []
        for s in range(N):
            rng = np.random.default_rng(s)
            e.set_command([0, 0, 0], stepping=False)
            o, e.max_steps = e.reset(seed=2000 + s)[0], 10 ** 6
            e._delay, e._dq = delay, []
            e._rl = dict(noise=1.0, vel=1.0, v_bias=rng.uniform(-0.1, 0.1, 3), h_bias=rng.uniform(-0.02, 0.02)) if sens else None
            for t in range(500):
                if t == 100:
                    e.set_command([0.1, 0, 0], stepping=True); x0 = e.data.qpos[0]
                o, _, term, _, _ = e.step(np.array(act(o), np.float32))
                if term:
                    break
            up += not term; secs.append((t + 1) / 50)
            ok += not term and e._steps_made > 0.6 * e._steps_asked and e.data.qpos[0] - x0 >= 0.4 * np.sqrt(9.81 * e.pelvis_z0)
        out.append(f"{name}: passed {ok}/{N} up {up}/{N} ({np.mean(secs):.1f} s)")
    print(f"{r:7s} | " + " | ".join(out), flush=True)
