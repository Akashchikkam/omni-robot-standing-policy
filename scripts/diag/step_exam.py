"""§5.86 Exam with NO support: per robot 5 starts, (a) stand 10 s, (b) stand 2 s then step in place 10 s.
    .venv/bin/python scripts/diag/step_exam.py runs/X [robots]"""
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
from policy import load_policy
from step_table_check import make

torch.set_num_threads(1)          # several exams run at once: one core each
act, _, cfg = load_policy(sys.argv[1])
N, tot = 5, [0, 0]
robots = (sys.argv[2] if len(sys.argv) > 2 else "asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,r1,t1,op3").split(",")
name = sys.argv[1].rstrip("/").split("/")[-1].replace("ckpt_0", "ckpt_").replace("ppo_", "")
for robot in robots:
    e = make(robot, cfg, 0.0)
    e.init_noise, e.max_steps = 0.02, 10 ** 6
    res = []
    for wait, secs, step in ((0, 10, False), (2, 10, True)):
        ok, ts, sm, sa = 0, [], 0, 0
        for seed in range(N):
            e.set_command([0, 0, 0], stepping=False)
            obs, t, term = e.reset(seed=seed)[0], 0, False
            e.max_steps = 10 ** 6
            while t < (wait + secs) * 50 and not term:
                if step and t == wait * 50:
                    e.set_command([0, 0, 0], stepping=True)
                obs, _, term, _, _ = e.step(act(obs)); t += 1
            made, asked = e._steps_made, e._steps_asked
            sm += made; sa += asked
            ok += not term and (not step or made > 0.8 * asked > 0)     # §5.88 waiting without steps is not stepping
            ts.append(max(0, t * 0.02 - wait))
        res.append((ok, np.mean(ts), sm, sa))
    tot[0] += res[0][0]; tot[1] += res[1][0]
    print(f"{name:16s} {robot:9s} stood {res[0][0]}/{N} | stepped 10 s {res[1][0]}/{N} (up {res[1][1]:4.1f} s on average, steps {res[1][2]}/{res[1][3]})", flush=True)
print(f"TOTAL {name:16s} stood {tot[0]}/{N * len(robots)} | stepped 10 s {tot[1]}/{N * len(robots)}", flush=True)
