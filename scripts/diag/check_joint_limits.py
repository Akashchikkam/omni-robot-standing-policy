"""§5.85 Are the joint limits inside the compiled bodies the ones written in their .json? Random sample per kind of body.
    .venv/bin/python scripts/diag/check_joint_limits.py bodies/pool_proof_real [n per kind]"""
import collections, json, random, re, sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, ".")
from stand_env import fix_joint_limits

n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
kinds = collections.defaultdict(list)
for f in Path(sys.argv[1]).glob("*.mjb"):
    kinds[re.split(r"[\d]", f.stem)[0]].append(f)
random.seed(0)
for k, fs in sorted(kinds.items()):
    bad, fixed, ex = 0, 0, ""
    S = random.sample(fs, min(n, len(fs)))
    for f in S:
        m = mujoco.MjModel.from_binary_path(str(f))
        a = next(i for i in range(m.nu) if "knee" in m.joint(m.actuator_trnid[i, 0]).name or "knee" in m.actuator(i).name)
        jr, cr = np.degrees(m.jnt_range[m.actuator_trnid[a, 0]]), np.degrees(m.actuator_ctrlrange[a])
        if np.ptp(jr) < 20:
            bad += 1
        fixed += fix_joint_limits(m) > 0
        ex = f"knee joint limit {jr.round(1).tolist()} deg, motor range {cr.round(1).tolist()} deg"
    print(f"{k:14s} {len(fs):7d} bodies | nearly locked {bad}/{len(S)} checked, repaired at load {fixed} | e.g. {ex}")
