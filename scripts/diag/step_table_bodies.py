"""§5.84 Does the step table work on generated bodies too? 4 bodies, policy off, harness on: joints asked vs reached."""
import json, os, re, sys, tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
import make_images as mi
from policy import load_policy

_, _, cfg = load_policy("runs/ppo_grid_v6_best")
allb = [(float(m[2]), float(m[1]), f) for f in Path("bodies/pool_grid").glob("g_m*_p0.0.json") if (m := re.match(r"g_m([\d.]+)_h([\d.]+)_p", f.stem))]
hs = sorted({h for h, _, _ in allb})
picks = []
for target in (70, 106, 142, 178):
    h = min(hs, key=lambda x: abs(x - target))
    picks.append(min((b for b in allb if b[0] == h), key=lambda b: abs(b[1] - 70 * (h / 175) ** 3))[2])
with tempfile.TemporaryDirectory() as tmp:
    for f in picks:
        for suf in (".json", ".mjb"):
            os.symlink(f.with_suffix(suf).resolve(), Path(tmp) / f.with_suffix(suf).name)
    for f in picks:
        e = mi.make_env(json.loads(f.read_text())["base"], cfg, pool=tmp, body=f.stem)
        e.set_walk(True, clock=True); e.set_step_motion(True); e.set_harness({b: 1.0 for b in ("proc", e.robot)})
        e.set_command([0, 0, 0], stepping=True); e.reset(seed=0)
        J, up, con, kn, asked, term = e._flex_idx(), [], [], [], [], False
        k0 = e.data.qpos[e.pol_qadr[J["knee"]]].copy()
        for t in range(250):
            asked.append(np.degrees(e.step_bend()))
            _, _, term, _, _ = e.step(np.zeros(13, np.float32))
            up.append([100 * (e.data.xpos[b][2] - z) for b, z in zip(e.foot_bodies, e._foot_z0)])
            con.append(e._foot_contacts()); kn.append(np.degrees(e.data.qpos[e.pol_qadr[J["knee"]]] - k0))
            if term: break
        up, con, kn = map(np.array, (up, con, kn))
        print(f"{f.stem:28s} L={e.pelvis_z0:.2f} m, harness {e.h_s:.1f} | steps {e._steps_made}/{e._steps_asked} | knee asked {np.max(asked):.0f}, moved L {kn[:,0].min():.0f}..{kn[:,0].max():.0f} R {kn[:,1].min():.0f}..{kn[:,1].max():.0f}"
              f" | highest foot L {up[:,0].max():.1f} R {up[:,1].max():.1f} cm (needs {e.pelvis_z0:.1f}) | off floor L {1-con[:,0].mean():.0%} R {1-con[:,1].mean():.0%} | sign knee {e.sign[J['knee']]}{' FELL' if term else ''}", flush=True)
