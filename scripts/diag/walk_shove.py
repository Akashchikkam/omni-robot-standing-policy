"""One shove WHILE WALKING: stand 2 s, walk at 0.1, after 2.5-3.4 s of walking (another moment of the step each time) the whole body gets a
sudden extra speed (as in training and shove_check.py), then 4 s more. No support. Survived = no fall for 4 s and still stepping in the last 2 s.
    .venv/bin/python -u scripts/diag/walk_shove.py runs/ppo_walk_v6_best h2,g1fast [starts per direction]"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
from policy import load_policy
from step_table_check import make

act, _, cfg = load_policy(sys.argv[1])
if "CATCH" in os.environ:                                # try the step-toward-the-fall rule on a policy that never saw it: CATCH=gain
    cfg["args"]["catch"] = float(os.environ["CATCH"])
SPEEDS = [float(x) for x in os.environ.get("SPEEDS", "0,0.3,0.5,1").split(",")]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 4
DIRS = {"forward": (1, 0), "back": (-1, 0), "left": (0, 1), "right": (0, -1)}


def run(e, dv, seed):
    """(survived, fell before the shove, s from shove to fall)"""
    e.set_command([0, 0, 0], stepping=False)
    o, e.max_steps = e.reset(seed=seed)[0], 10 ** 6
    hit = 100 + 125 + int(45 * (seed % N) / N)
    for t in range(hit + 200):
        if t == 100:
            e.set_command([0.1, 0, 0], stepping=True)
        if t == hit:
            e.data.qvel[:2] += dv
        if t == hit + 100:
            made = e._steps_made
        o, _, term, _, _ = e.step(np.array(act(o), np.float32))
        if term:
            return False, t < hit, (t - hit) / 50
    return e._steps_made > made, False, 4.0


for r in sys.argv[2].split(","):
    e, out = make(r, cfg, 0.0), []
    e.init_noise = 0.02
    for v in SPEEDS:
        R = {d: [run(e, v * np.array(x, float), 2000 + s) for s in range(N)] for d, x in (DIRS.items() if v else [("none", (0, 0))])}
        al = [x for q in R.values() for x in q]
        late = [x[2] for x in al if not x[0] and not x[1] and x[2] < 4]
        out.append(f"{v:g} m/s: {sum(x[0] for x in al):2d}/{len(al)}" + (" (" + " ".join(f"{d} {sum(x[0] for x in q)}" for d, q in R.items()) + ")" if v else "")
                   + (f" falls after {np.mean(late):.1f} s" if late else "") + (f" [{sum(x[1] for x in al)} fell before the shove]" if any(x[1] for x in al) else ""))
    print(f"{r:7s} | " + " | ".join(out), flush=True)
print("done", flush=True)
