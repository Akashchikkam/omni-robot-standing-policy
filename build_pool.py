"""Build a pool of randomly varied training bodies once and save them as compiled MuJoCo files (.mjb).

Building a body compiles its meshes (~0.2-7 s, up to ~3 GB RAM at peak), too heavy to do inside 8 training
processes. The training envs only load these files. One process per base robot keeps memory bounded:

    for b in asimov g1fast h1 t1 n1 adam_lite apollo berkeley op3; do .venv/bin/python -u build_pool.py --base $b; done

Each body: bodies/<pool>/<base>_<k>.mjb + .json (canonical joint signs, joint map, feet, variant params, d).
Difficulty d is spread evenly over [0, 1] (k = 0 is the robot as built). Hold-out robots cannot be built here.
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import mujoco
import numpy as np

import robots

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--n", type=int, default=24, help="varied bodies per base robot (plus the robot as built)")
    ap.add_argument("--pool", default="pool_v1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assert args.base not in robots.UNSEEN, "unseen test robots are never used in training"
    out = HERE / "bodies" / args.pool
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(zlib.crc32(args.base.encode()) + 1000 * args.seed)
    ref = robots._finish("asimov", robots.scene.build_model()[0], None)[0].model
    nominal_sign = None
    t_all = time.time()
    for k in range(args.n + 1):
        d = 0.0 if k == 0 else (k - 0.5) / args.n
        t = time.time()
        r = robots.make_extreme_variant(args.base, d, rng, ref, strip_visual=True)
        if nominal_sign is None:
            nominal_sign = r.sign.copy()
        ok = bool(np.all(r.sign == nominal_sign))
        name = f"{args.base}_{k:02d}"
        if ok:
            mujoco.mj_saveModel(r.model, str(out / f"{name}.mjb"), None)
            meta = dict(base=args.base, sign=r.sign.tolist(), joint_map=r.joint_map, foot_bodies=list(r.foot_bodies),
                        stand_z=float(r.stand_z), variant={k2: (float(v) if not isinstance(v, str) else v)
                                                           for k2, v in r.variant.items()})
            (out / f"{name}.json").write_text(json.dumps(meta))
        size = (out / f"{name}.mjb").stat().st_size / 1e6 if ok else 0
        v = r.variant
        print(f"{name}  d {d:.2f}  mass {r.model.body_subtreemass[1]:6.1f} kg  height {r.stand_z:.2f} m  "
              f"size x{v['scale']:.2f}  top x{v['upper']:.2f}  motors kp x{v['kp']:.2f} torque x{v['torque']:.2f}  "
              f"foot x{v['foot']:.2f}  {size:5.1f} MB  {time.time() - t:4.1f}s  {'saved' if ok else 'SKIPPED (sign flip)'}",
              flush=True)
    print(f"{args.base}: done in {time.time() - t_all:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
