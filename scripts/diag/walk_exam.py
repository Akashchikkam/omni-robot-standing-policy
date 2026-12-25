"""§5.97 Does it walk? No noise. Per robot and speed (body units; 0.1 = about 0.27 m/s for a 0.75 m pelvis): stand 2 s, walk 8 s, stand 3 s.
    .venv/bin/python -u scripts/diag/walk_exam.py runs/X robot[,robot] [harness levels, default 0] [starts, default 5]
"walked" = no fall in the 8 s, more than 60 % of the asked steps, and 50 % of the asked distance."""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
levels = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0").split(",")]
N, tot, cnt = int(sys.argv[4]) if len(sys.argv) > 4 else 5, 0, 0
for robot in sys.argv[2].split(","):
    for H in levels:
        for v in (0.0, 0.05, 0.1):
            e = make(robot, cfg, H)
            e.set_walk_table(True)
            e.init_noise, ok, up, dist, made, asked, stop = 0.02, 0, [], [], 0, 0, 0
            for seed in range(N):
                e.set_command([0, 0, 0], stepping=False)
                obs, t, term, x0, gone, walked = e.reset(seed=seed)[0], 0, False, None, 0.0, None
                e.max_steps = 10 ** 6
                while t < 650 and not term:
                    if t == 100:
                        e.set_command([v, 0, 0], stepping=True)
                    if t == 500:
                        walked = (gone, e._steps_made, e._steps_asked)
                        e.set_command([0, 0, 0], stepping=False)
                    obs, _, term, _, _ = e.step(act(obs)); t += 1
                    if 100 <= t <= 500:
                        gone += e._body_velocity()[0] * np.sqrt(9.81 * e.pelvis_z0) * 0.02
                if t <= 100:
                    continue
                g, m, k = walked or (gone, e._steps_made, e._steps_asked)
                up.append(min(t, 500) / 50 - 2); dist.append(g); made += m; asked += k
                want = v * np.sqrt(9.81 * e.pelvis_z0) * 8
                good = walked is not None and m > 0.6 * k > 0 and (v == 0 or g > 0.5 * want)
                ok += good; stop += good and not term
            tot += ok * (H == 0); cnt += N * (H == 0)
            print(f"{robot:9s} harness {H:.2f} speed {v:.2f} | walked {ok}/{N} | up {np.mean(up) if up else 0:3.1f} of 8 s | went {np.mean(dist) if dist else 0:+.2f} m of "
                  f"{v * np.sqrt(9.81 * e.pelvis_z0) * 8:.2f} | steps {made}/{asked} | then stood 3 s {stop}/{ok}", flush=True)
if cnt:
    print(f"TOTAL no support walked {tot}/{cnt}", flush=True)
