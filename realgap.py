"""Reality-gap test: how much of a policy's standing survives the flaws of a real robot? (no hardware needed)

Same bodies, seeds and recovery rule as bench.py (real body d = 0 + one held-out variant d = 0.375 per robot), a
shorter test per condition: quiet 2 x 20 s + pushes 8 directions x 0.4 / 0.8 / 1.2 m/s. Every condition is compared
with the clean simulation.

  sensors   IMU noise (gravity 0.02, gyro 0.05 rad/s), joint angle 0.01 rad, joint speed 0.2 rad/s, motor torque 5%
  linvel    the policy gets body velocity as a real estimator would: true + per-episode bias (+-0.1 m/s) + noise 0.1
  height    pelvis height from leg kinematics: bias +-2 cm + noise 1 cm
  delay20 / delay40   20 / 40 ms from sensing to acting (1 / 2 control steps)
  motors    each leg motor stiffness x U(0.8, 1.2), torque limit -20%, joint friction 2% of the limit
  payload   +10% body mass on the pelvis, centre of mass moved 3 cm forward, 2 cm sideways
  slippery  ground contact friction x 0.5 (feet and floor)
  softfloor floor contact 2.5x softer
  physics-pgs / physics-euler   other MuJoCo solver (PGS + pyramidal cones) / integrator (Euler)
  all-real  sensors + linvel + height + delay20 + motors + payload together

Motion safety (clean, 20 s with one 0.6 m/s push at 5 s): share of action power above 5 Hz (motors can't follow fast
twitching), time any leg motor is at its torque limit, highest joint speed, mean mechanical power per kg.

    .venv/bin/python -u realgap.py runs/ppo_bigpool_v1_backup runs/ppo_proper_v1_part3_backup 2>&1 | tee evals/realgap_v1.txt
"""
import argparse
import collections
import json
import multiprocessing as mp
from pathlib import Path

import mujoco
import numpy as np

import bench

BODIES = ["asimov_00", "asimov_02", "g1fast_00", "g1fast_02", "h1_00", "h1_02", "n1_00", "n1_02",
          "apollo_00", "apollo_02"]
CONDS = ["clean", "sensors", "linvel", "height", "delay20", "delay40", "motors", "payload", "slippery", "softfloor",
         "physics-pgs", "physics-euler", "all-real"]
SIZES = [0.4, 0.8, 1.2]
N = 13                                       # policy joints; frame = grav 3, gyro 3, linvel 3, height 1, q, qd, a, tau, err
G, W, V, H = slice(0, 3), slice(3, 6), slice(6, 9), 9
Q, QD, TAU = slice(10, 10 + N), slice(10 + N, 10 + 2 * N), slice(10 + 3 * N, 10 + 4 * N)


def obs_flaws(env, cond, rng):
    """Corrupt what the policy senses (every frame that goes into its history)."""
    flags = {"sensors", "linvel", "height"} if cond == "all-real" else {cond}
    if not flags & {"sensors", "linvel", "height"}:
        return
    orig, orig_reset = env._frame, env.reset
    state = dict(bias_v=np.zeros(3), bias_h=0.0)

    def reset(*a, **kw):                     # a new estimator bias every episode (set before the first frame)
        state.update(bias_v=rng.uniform(-0.1, 0.1, 3), bias_h=rng.uniform(-0.02, 0.02))
        return orig_reset(*a, **kw)
    env.reset = reset

    def frame():
        f = orig().copy()
        v = env.valid
        if "sensors" in flags:
            f[G] += rng.normal(0, 0.02, 3)
            f[W] += rng.normal(0, 0.05, 3) * 0.25
            f[Q] += v * rng.normal(0, 0.01, N)
            f[QD] += v * rng.normal(0, 0.2, N) * 0.05
            f[TAU] *= 1 + rng.normal(0, 0.05, N)
        if "linvel" in flags:
            f[V] += state["bias_v"] + rng.normal(0, 0.1, 3)
        if "height" in flags:
            f[H] += state["bias_h"] + rng.normal(0, 0.01)
        return f.astype(np.float32)
    env._frame = frame


def model_flaws(env, cond, rng):
    """Change the robot / world / physics. The pool body's model object is kept by the env, so this lasts."""
    m = env.model
    flags = {"motors", "payload"} if cond == "all-real" else {cond}
    if "motors" in flags:
        for a in env.pol_act[env.valid > 0]:
            k = rng.uniform(0.8, 1.2)
            m.actuator_gainprm[a, 0] *= k
            m.actuator_biasprm[a, 1] *= k
            m.actuator_forcerange[a] *= 0.8
            j = m.actuator_trnid[a, 0]
            m.dof_frictionloss[m.jnt_dofadr[j]] = 0.02 * m.actuator_forcerange[a, 1]
    if "payload" in flags:
        M = m.body_subtreemass[1] if m.body_subtreemass[1] > 0 else m.body_mass.sum()
        m0 = m.body_mass[1]
        m.body_mass[1] += 0.1 * M
        m.body_inertia[1] *= m.body_mass[1] / m0
        m.body_ipos[1] += np.array([0.03, 0.02, 0.0]) * (M / m.body_mass[1])
    if "slippery" in flags:
        m.geom_friction[:, 0] *= 0.5                     # contact uses the higher of the two: halve all
    if "softfloor" in flags:
        m.geom_solref[env.floor_id, 0] = 0.05
    if "physics-pgs" in flags:
        m.opt.solver = mujoco.mjtSolver.mjSOL_PGS
        m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    if "physics-euler" in flags:
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER


def delayed(act, cond):
    k = 2 if cond == "delay40" else 1 if cond in ("delay20", "all-real") else 0
    if k == 0:
        return act, lambda: None
    buf = collections.deque()

    def a(obs):
        buf.append(act(obs))
        return buf.popleft() if len(buf) > k else np.zeros_like(buf[0])
    return a, buf.clear


def safety_run(env, act):
    """Clean: 20 s, one 0.6 m/s forward push at 5 s. Motion numbers a real motor would care about."""
    obs, _ = env.reset(seed=4242)
    m, d = env.model, env.data
    acts, sat, qd_max, power = [], 0, 0.0, []
    fr = np.maximum(m.actuator_forcerange[env.pol_act, 1], 1e-6)
    v = env.valid > 0
    fell = False
    for t in range(1000):
        if t == 250:
            yaw = env._yaw()
            d.qvel[0:2] += 0.6 * np.array([np.cos(yaw), np.sin(yaw)])
            env.last_push_step = env.steps
        a = act(obs)
        acts.append(np.asarray(a, float)[:N].copy())
        obs, _, term, _, _ = env.step(a)
        tau = d.actuator_force[env.pol_act]
        qd = d.qvel[env.pol_vadr]
        sat += int(np.any((np.abs(tau) >= 0.95 * fr)[v]))
        qd_max = max(qd_max, float(np.max(np.abs(qd[v]))))
        power.append(float(np.sum(np.abs(tau * qd)[v])))
        if term:
            fell = True
            break
    A = np.array(acts)[:, v]
    A = A - A.mean(0)
    spec = np.abs(np.fft.rfft(A, axis=0)) ** 2
    f = np.fft.rfftfreq(len(A), 0.02)
    hf = float(spec[f > 5].sum() / max(spec[f > 0.2].sum(), 1e-9))
    M = m.body_subtreemass[1]
    return dict(fell=fell, hf=hf, sat=sat / len(acts), qd_max=qd_max, w_per_kg=float(np.mean(power) / M))


def job(args):
    run_dir, pool, base, name, cond, seed = args
    import torch
    torch.set_num_threads(1)
    bench.QUIET_S = 20.0                                 # workers are spawned: set it here
    from policy import load_policy
    act0, _, cfg = load_policy(run_dir)
    env = bench.make_env(cfg, pool, base, name)
    env.reset(seed=0)                                    # loads this body; model changes below then stay
    rng = np.random.default_rng(seed)
    model_flaws(env, cond, rng)
    obs_flaws(env, cond, rng)
    act, clear = delayed(act0, cond)
    L = json.loads((Path(pool) / f"{name}.json").read_text())["variant"]["formula"]["leg_len_m"]
    quiet = []
    for i in range(2):
        clear()
        quiet.append(bench.quiet_run(env, act, 1000 + i, L))
    pushes = []
    for i, ang in enumerate(bench.DIRS):
        for j, s in enumerate(SIZES):
            clear()
            pushes.append(bench.push_run(env, act, 2000 + 10 * i + j, ang, s))
    safety = safety_run(env, act0) if cond == "clean" else None
    return run_dir, name, cond, quiet, pushes, safety


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--pool", default="bodies/bench")
    ap.add_argument("--conds", default=",".join(CONDS))
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    bench.QUIET_S = 20.0
    conds = args.conds.split(",")
    names = {r: r.rstrip("/").split("/")[-1].replace("_backup", "") for r in args.runs}
    print(f"reality gap: {len(BODIES)} bodies x {len(conds)} conditions x {len(args.runs)} policies; "
          f"quiet 2 x 20 s, pushes 8 dirs x {SIZES} m/s", flush=True)
    jobs = [(r, args.pool, n.rsplit("_", 1)[0], n, c, 77 + 1000 * k + 31 * b)
            for r in args.runs for k, c in enumerate(conds) for b, n in enumerate(BODIES)]
    res = {}
    with mp.Pool(args.procs) as pool:
        for run_dir, name, cond, quiet, pushes, safety in pool.imap_unordered(job, jobs):
            res[(run_dir, name, cond)] = (quiet, pushes, safety)
            print(f"  ... {names[run_dir]:18s} {cond:13s} {name:10s} quiet {sum(q['stood'] for q in quiet)}/2  "
                  f"steps/min {np.mean([q['steps_min'] for q in quiet]):5.1f}  pushes recovered "
                  f"{np.mean([p['ok'] for p in pushes]):4.0%}  fell {np.mean([p['fell'] for p in pushes]):4.0%}", flush=True)

    print("\n================ REALITY GAP (all 10 bodies; recovered = ended standing still) ================")
    for r in args.runs:
        print(f"\n{names[r]}")
        print(f"  {'condition':13s} {'quiet stood':>11s} {'steps/min':>9s} {'pushes recovered':>16s} {'fell':>5s}   "
              + "  ".join(f"{b.rsplit('_', 1)[0][:6]:>6s}" for b in BODIES[::2]) + "   (recovered per robot)")
        base_rec = None
        for c in conds:
            rows = [res[(r, n, c)] for n in BODIES]
            qs = [q for qu, _, _ in rows for q in qu]
            ps = [p for _, pu, _ in rows for p in pu]
            rec = np.mean([p["ok"] for p in ps])
            base_rec = rec if c == "clean" else base_rec
            per = []
            for b in BODIES[::2]:
                base = b.rsplit("_", 1)[0]
                per.append(np.mean([p["ok"] for n in BODIES if n.startswith(base + "_") for p in res[(r, n, c)][1]]))
            drop = "" if c == "clean" else f" ({(rec - base_rec) * 100:+4.0f})"
            print(f"  {c:13s} {sum(q['stood'] for q in qs):5d}/{len(qs):<5d} {np.mean([q['steps_min'] for q in qs]):9.1f} "
                  f"{rec:9.0%}{drop:7s} {np.mean([p['fell'] for p in ps]):5.0%}   " + "  ".join(f"{x:6.0%}" for x in per))
        print("  motion safety (clean, 20 s, one 0.6 m/s push at 5 s):")
        for n in BODIES:
            s = res[(r, n, "clean")][2]
            print(f"    {n:10s} {'FELL' if s['fell'] else 'stood'}  action power >5 Hz {s['hf']:5.1%}  "
                  f"time at torque limit {s['sat']:5.1%}  max joint speed {s['qd_max']:5.1f} rad/s  "
                  f"mech power {s['w_per_kg']:5.2f} W/kg", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps([dict(run=r, body=n, cond=c, quiet=q, pushes=p, safety=s)
                                              for (r, n, c), (q, p, s) in res.items()], default=float, indent=1))
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
