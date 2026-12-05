"""Apollo with stiffer motors (nothing trained): multiply kp (and kv by sqrt) of chosen leg motors, quiet 20 s episodes.

    .venv/bin/python -u diagnose_apollo_stiff.py runs/ppo_formula_v2_backup 2>&1 | tee logs/diagnose_apollo_stiff.log
"""
import sys
import numpy as np
from stand_env import AsimovStandEnv
from one_student import load_one_policy

run = sys.argv[1]
act, _, cfg = load_one_policy(run)
GROUPS = {} if "--only-cmd" in sys.argv else {"ankles": (4, 5, 10, 11), "knees+ankles": (3, 4, 5, 9, 10, 11), "all legs": tuple(range(12))}
for gname, idx in GROUPS.items():
    for k in (1.0, 2.0, 3.0, 5.0):
        if k == 1.0 and gname != "ankles":
            continue
        e = AsimovStandEnv(push_prob=0, task=cfg["task"], action_limit=cfg["action_limit"], robot="apollo",
                           history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"])
        m = e.model
        for i in idx:
            a = e.pol_act[i]
            m.actuator_gainprm[a, 0] *= k; m.actuator_biasprm[a, 1] *= k; m.actuator_biasprm[a, 2] *= np.sqrt(k)
        L = []
        for s in range(8):
            o, _ = e.reset(seed=300 + s); t = 0; done = False
            while not done:
                o, _, a_, b_, _ = e.step(act(o)); t += 1; done = a_ or b_
            L.append(round(t / 50, 1))
        print(f"  {gname:13s} kp x{k:.0f}: mean {np.mean(L):5.1f} s, full 20 s {sum(x >= 20 for x in L)}/8  {L}", flush=True)

# test 2: same policy, commands multiplied by c (c < 1 = gentler)
print("\ncommands x c (normal motors):", flush=True)
for c in (0.75, 0.5, 0.25):
    e = AsimovStandEnv(push_prob=0, task=cfg["task"], action_limit=cfg["action_limit"], robot="apollo",
                       history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"])
    L = []
    for s in range(8):
        o, _ = e.reset(seed=300 + s); t = 0; done = False
        while not done:
            o, _, a_, b_, _ = e.step(c * act(o)); t += 1; done = a_ or b_
        L.append(round(t / 50, 1))
    print(f"  c {c:.2f}: mean {np.mean(L):5.1f} s, full 20 s {sum(x >= 20 for x in L)}/8  {L}", flush=True)
