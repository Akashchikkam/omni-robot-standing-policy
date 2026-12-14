"""Check a training setup BEFORE training (§5.51): run the policy we resume from under the exact settings of the
planned run and fail on the mistakes that each cost a training round:

  1. start pose: every episode must start with the soles on the floor (the stance cache once gave most Apollo
     episodes another body's keyframe -> robot dropped or sunk at reset);
  2. falling must never pay: discounted value of standers > fallers, and the per-step reward while standing > 0
     (an uncapped foot penalty once made falling at 3 s the best choice);
  3. stepping must not pay while standing quietly: corrective-step + step reward per step on standers ~ 0
     (otherwise the policy learns to shuffle instead of stand);
  4. the trainer will warm the critic up when any value setting changed (printed for review).

    .venv/bin/python -u preflight.py --resume runs/X --bases apollo --stance '{...}' --spread-pen 1 --episode-s 20 \\
        --gamma 0.995 --noise-scale apollo:0.15
Exit code 1 if any check fails.
"""
import argparse
import json
import multiprocessing as mp
import sys

import numpy as np


def job(a):
    run, base, ns, o = a
    import mujoco
    import torch
    torch.set_num_threads(1)
    from policy import load_policy
    from stand_env import AsimovStandEnv
    from train import RANDOMIZE
    act, _, cfg = load_policy(run)
    e = AsimovStandEnv(task=o["task"], action_limit=cfg["action_limit"], robot=base, randomize=RANDOMIZE,
                       history=cfg["history"], history_stride=cfg["history_stride"], feel=True, priv=False,
                       joint_limits=None)
    e.set_body_pool(o["pool"], [base], 4)
    e.set_beta({base: 0.0})
    e.set_ladder({base: 0.0})
    e.set_stance(json.loads(o["stance"]) if o["stance"] else {})
    e.set_episode_seconds(o["episode_s"])
    e.set_push(0.0, 0.0)
    e.set_fall_penalty(o["fall_pen"])
    e.set_feet_fix(o["slide_pen"], o["spread_pen"])
    e.set_stand_weights(o["up_w"], o["quiet_w"])
    if cfg.get("args", {}).get("angle_language"):
        e.set_angle_language(True)
    if o["foot_level"]:
        e.set_foot_level(o["foot_level"])
    if o["flat_feet"]:
        e.set_flat_feet(o["flat_feet"], o["flat_w"])
    if o["knee_bend"]:
        e.set_knee_bend(o["knee_bend"], 0.5)
    rec = []
    orig = e._proper_stand_reward

    def wrapped(tilt2, dz, pose_err, jvel, torque, action, contact, foot_speed2, step_rew, corrective, speed2):
        settled = np.clip((e.steps - e.last_push_step - 75) / 75.0, 0.0, 1.0)
        r = orig(tilt2, dz, pose_err, jvel, torque, action, contact, foot_speed2, step_rew, corrective, speed2)
        rec.append((r, float(corrective) + (1 - settled) * 3.0 * float(step_rew), float(contact.all())))
        return r
    e._proper_stand_reward = wrapped
    rng = np.random.default_rng(0)
    sd = o["std"] * ns
    eps, bad_start = [], 0
    for i in range(o["episodes"]):
        obs, _ = e.reset(seed=4000 + i)
        m, d = e.model, e.data
        soles = [g for g in range(m.ngeom) if "_foot" in (m.geom(g).name or "") and "collision" in m.geom(g).name]
        k = mujoco.MjData(m)                  # the keyframe itself, before the reset's random joint jitter (+-1.6 cm)
        k.qpos[:] = m.key_qpos[e.key.id]
        mujoco.mj_kinematics(m, k)
        low = min(k.geom_xpos[g][2] - m.geom_size[g][0] for g in soles)
        bad_start += abs(low) > 0.01          # a keyframe built for another body is off by ~2.4 cm (median)
        rec.clear()
        done, fell, downs, prev, feet = False, False, 0, None, []
        side = {s: [g for g in soles if m.geom(g).name.startswith(s)] for s in ("left", "right")}
        while not done:
            a = act(obs)
            obs, r, term, trunc, info = e.step(a + sd * rng.standard_normal(a.shape))
            done, fell = term or trunc, bool(info.get("fell"))
            c = e._foot_contacts()
            if prev is not None:
                downs += int(np.sum(c & ~prev))
            prev = c.copy()
            if e.steps > 75:                  # feet while standing: sole tilt from flat (deg) and sole points down
                on = {g for cc in d.contact[:d.ncon] for g in (cc.geom1, cc.geom2)}
                feet.append([np.degrees(np.arccos(np.clip((d.xmat[b].reshape(3, 3) @ n)[2], -1, 1)))
                             for b, n in zip(e.foot_bodies, e._sole_n)] + [len(on & set(side[s])) for s in side])
        rs = np.array([x[0] for x in rec])
        if fell:
            rs[-1] -= o["fall_pen"]
        eps.append(dict(fell=fell, secs=len(rec) * 0.02, v=float(np.sum(rs * o["gamma"] ** np.arange(len(rs)))),
                        r=float(np.mean([x[0] for x in rec[75:]] or [np.nan])),
                        step_pay=float(np.mean([x[1] for x in rec[75:]] or [np.nan])),
                        downs_min=downs / max(len(rec) * 0.02 / 60, 1e-9),
                        feet=np.mean(feet, 0) if feet else np.full(4, np.nan)))
    return base, sd, bad_start, eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", required=True)
    ap.add_argument("--bases", default="asimov,g1fast,h1,n1,apollo")
    ap.add_argument("--pool", default="bodies/pool_f4")
    ap.add_argument("--task", default="recover9")
    ap.add_argument("--stance", default="")
    ap.add_argument("--spread-pen", type=float, default=0.0)
    ap.add_argument("--slide-pen", type=float, default=0.0)
    ap.add_argument("--episode-s", type=float, default=20.0)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--fall-pen", type=float, default=200.0)
    ap.add_argument("--knee-bend", type=float, default=0.0)
    ap.add_argument("--flat-feet", type=float, default=0.0)
    ap.add_argument("--flat-w", type=float, default=0.5)
    ap.add_argument("--up-w", type=float, default=0.3)
    ap.add_argument("--quiet-w", type=float, default=2.5)
    ap.add_argument("--foot-level", type=float, default=0.0)
    ap.add_argument("--std", type=float, default=0.15)
    ap.add_argument("--noise-scale", default="")
    ap.add_argument("--episodes", type=int, default=8)
    a = ap.parse_args()
    o = dict(task=a.task, pool=a.pool, stance=a.stance, spread_pen=a.spread_pen, slide_pen=a.slide_pen,
             episode_s=a.episode_s, gamma=a.gamma, fall_pen=a.fall_pen, std=a.std, episodes=a.episodes,
             knee_bend=a.knee_bend, flat_feet=a.flat_feet, flat_w=a.flat_w,
             up_w=a.up_w, quiet_w=a.quiet_w, foot_level=a.foot_level)
    nz = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in a.noise_scale.split(",") if kv}
    bases = a.bases.split(",")
    ok = True
    with mp.get_context("spawn").Pool(min(5, len(bases))) as p:
        for base, sd, bad, eps in p.imap(job, [(a.resume, b, nz.get(b, 1.0), o) for b in bases]):
            st = [x for x in eps if not x["fell"]]
            fa = [x for x in eps if x["fell"]]
            mean = lambda xs, k: float(np.nanmean([x[k] for x in xs])) if xs else float("nan")
            vs, vf, rs, sp = mean(st, "v"), mean(fa, "v"), mean(st, "r"), mean(st, "step_pay")
            checks = [("start pose on the floor", bad == 0, f"{bad}/{len(eps)} keyframes > 1 cm off the floor"),
                      ("standing pays per step", not st or rs > 0, f"{rs:+.2f}/step while standing"),
                      ("standing beats falling", not (st and fa) or vs > vf, f"value standers {vs:+.0f} vs fallers {vf:+.0f}"),
                      ("stepping not paid when quiet", not st or sp < 0.05, f"step pay {sp:+.3f}/step on standers")]
            print(f"\n{base} (noise {sd:.3f}): stood {len(st)}/{len(eps)}, mean {mean(eps, 'secs'):.1f} s, "
                  f"touch-downs {mean(eps, 'downs_min'):.0f}/min")
            ft = np.nanmean([x["feet"] for x in eps], 0)
            print(f"  feet  sole tilt from flat L {ft[0]:4.1f} / R {ft[1]:4.1f} deg, sole points down L {ft[2]:.1f} / R {ft[3]:.1f}"
                  f"  (target < 3 deg, all points down)")
            for name, good, msg in checks:
                print(f"  {'PASS' if good else 'FAIL'}  {name:30s} {msg}")
                ok &= bool(good)
            if not st:
                print("  WARN  no episode stood: value checks cannot be judged")
    print("\nPREFLIGHT", "OK" if ok else "FAILED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    sys.path.insert(0, ".")
    main()
