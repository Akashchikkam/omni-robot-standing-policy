"""§5.85 Do policies stand on generated bodies? Random bodies of the grid, 10 s, no shoves, with the old (locked) and the
repaired joint limits.   .venv/bin/python scripts/diag/generated_bodies_check.py runs/X [n]"""
import json, os, random, re, sys, tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import make_images as mi
import stand_env
from policy import load_policy

act, _, cfg = load_policy(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
fs = [Path("bodies/pool_grid") / x for x in random.Random(1).sample(sorted(x for x in os.listdir("bodies/pool_grid") if x.endswith(".json")), n)]
fix = stand_env.fix_joint_limits
for name, f_ in (("locked (as trained)", lambda m: 0), ("repaired", fix)):
    stand_env.fix_joint_limits = f_
    ok, knee, secs = 0, [], []
    with tempfile.TemporaryDirectory() as tmp:
        for f in fs:
            for suf in (".json", ".mjb"):
                os.symlink(f.with_suffix(suf).resolve(), Path(tmp) / f.with_suffix(suf).name)
        for f in fs:
            e = mi.make_env("proc", cfg, pool=tmp, body=f.stem)
            if cfg["args"].get("walk"):
                e.set_walk(True, clock=bool(cfg["args"].get("walk_clock"))); e.set_command([0, 0, 0])
            obs, term, t = e.reset(seed=0)[0], False, 0
            while t < 500 and not term:
                obs, _, term, _, _ = e.step(act(obs)); t += 1
            ok += not term; secs.append(t * 0.02)
            if not term:
                i = e._flex_idx()["knee"][0]; knee.append(np.degrees(e.sign[i] * e.data.qpos[e.pol_qadr[i]]))
    print(f"{sys.argv[1]:28s} {name:20s} stood {ok}/{n} (mean {np.mean(secs):.1f} s) | knee bend while standing {np.mean(knee) if knee else float('nan'):.0f} deg", flush=True)
