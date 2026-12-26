"""§5.104 Would correcting the speed help? The step table's stride follows the asked speed blindly; here it also gets the sum of the speed error
(asked - reached, mean over half a stride) x gain: too slow -> longer steps, too fast -> shorter. Same rule for every robot, no training, no support,
3 starts, stand 2 s + 8 s at speed 0 / 0.05 / 0.1.    .venv/bin/python -u scripts/diag/speed_loop.py runs/X asimov,h1 [gains]"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
CAP = 0.12
for r in sys.argv[2].split(","):
    for k in [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,0.3").split(",")]:
        e, out = make(r, cfg, 0.0), []
        e.init_noise = 0.02
        blind, st = e._update_walk, {"base": 0.0, "sum": 0.0}

        def loop():
            e._amp = st["base"]
            blind()
            st["base"] = e._amp
            if e._moving():
                w0 = np.sqrt(9.81 / e.pelvis_z0)
                st["sum"] = float(np.clip(st["sum"] + k * (e.cmd[0] - e._v_avg[0]) * w0 * 0.02, -CAP, CAP))
                e._amp += st["sum"]
        e._update_walk = loop
        for V in (0.0, 0.05, 0.1):
            up, vs, m, a = [], [], 0, 0
            for s in range(3):
                e.set_command([0, 0, 0], stepping=False)
                o, e.max_steps = e.reset(seed=s)[0], 10 ** 6
                st.update(base=0.0, sum=0.0)
                for t in range(500):
                    if t == 100:
                        e.set_command([V, 0, 0], stepping=True)
                    o, _, term, _, _ = e.step(np.array(act(o), np.float32))
                    if t >= 200:
                        vs.append(e._body_velocity()[0])
                    if term:
                        break
                up.append((t + 1) / 50 - 2); m += e._steps_made; a += e._steps_asked
            out.append(f"{V:g}: {np.mean(vs) if vs else 0:+.3f} up {np.mean(up):.1f} {m:2d}/{a:2d}")
        print(f"{r:10s} gain {k:g} | " + " | ".join(out), flush=True)
