"""Standing benchmark: fixed bodies, fixed seeds, fixed pushes, so every policy gets exactly the same test.

Method (common push-recovery practice: swept push size x directions, a fixed recovery rule, success per push
size, and the largest push survived 80% / 50% of the time):

  bodies   bodies/bench: per training robot the REAL robot (d = 0) + 4 held-out formula bodies
           (d 0.125 / 0.375 / 0.625 / 0.875, seed 77: never in any training pool). No randomization, no bad starts.
  quiet    3 runs x 30 s, no pushes. Did it stay up; sway of the pelvis (cm and % of leg length, last 20 s);
           foot touch-downs per minute (a good stander takes ~0); time on one foot; stance error at the end.
  push     8 directions (forward, forward-left, left, ... relative to the robot) x 8 sizes, dv = 0.2 ... 1.6 m/s
           instant pelvis velocity kick after 2 s of standing; then 6 s.
           RECOVERED = did not fall AND for the last 0.5 s: both feet down, tilt < 10 deg, pelvis speed < 0.1 m/s.
           Recovery time = from the push until it was recovered and stayed so. Steps = touch-downs after the push.
  scores   success per push size (mean over directions); V80 / V50 = largest push size up to which every size is
           recovered >= 80% / 50% of the time (also in body units: dv / sqrt(g L)); AUC = mean success over the grid.

    .venv/bin/python -u bench.py runs/ppo_omni_v3_backup runs/ppo_bigpool_v1_backup 2>&1 | tee evals/bench_<name>.txt
Build the bench bodies once (held-out seed):
    .venv/bin/python -u body_formula.py --bases asimov,g1fast,h1,n1,apollo --n 4 --pool bench --seed 77
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

BASES = ["asimov", "g1fast", "h1", "n1", "apollo"]
DT = 0.02
DIRS = np.radians(np.arange(0, 360, 45))                      # 0 = forward, 90 = left (robot frame)
DIR_NAMES = ["fwd", "fwd-L", "left", "back-L", "back", "back-R", "right", "fwd-R"]
SIZES = np.round(np.arange(0.2, 1.61, 0.2), 2)               # m/s
QUIET_RUNS, QUIET_S = 3, 30.0
SETTLE_S, AFTER_S = 2.0, 6.0
HOLD_S, TILT_OK, SPEED_OK = 0.5, 10.0, 0.1


def make_env(cfg, pool, base, name):
    from stand_env import AsimovStandEnv
    env = AsimovStandEnv(task="recover7", action_limit=cfg["action_limit"], robot="asimov", randomize=None,
                         history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"],
                         priv=False, joint_limits=None, push_prob=0.0)
    env.set_body_pool(pool, [base], 2)
    env.body_pool = {name: env.body_pool[name]}               # exactly this body
    env.set_beta({base: 1.0})
    env.set_episode_seconds(60.0)
    if cfg.get("args", {}).get("stance"):                     # the run's own stand pose (§5.50)
        if cfg["args"].get("body_setup"):
            env.set_body_setup(True)                # §5.101
        env.set_stance(json.loads(cfg["args"]["stance"]))
    if cfg.get("args", {}).get("cmd_scale"):                 # the run's stiffness-scaled command range (§5.64)
        env.set_cmd_scale(True)
    if cfg.get("args", {}).get("angle_language"):            # the run's common angle language (§5.60)
        env.set_angle_language(True)
    if cfg.get("args", {}).get("foot_level"):                 # the run's built-in foot levelling (§5.59)
        env.set_foot_level(cfg["args"]["foot_level"], float(str(cfg.get("args", {}).get("foot_cap") or "0.5").split(":")[-1]),
                           bool(cfg.get("args", {}).get("foot_level_roll")))
    return env


def ok_now(env):
    g = env._gravity_in_base()
    tilt = np.degrees(np.arccos(np.clip(-g[2], -1, 1)))
    return bool(env._foot_contacts().all()) and tilt < TILT_OK and np.linalg.norm(env.data.qvel[0:2]) < SPEED_OK


def quiet_run(env, act, seed, L):
    obs, _ = env.reset(seed=seed)
    d, n = env.data, int(QUIET_S / DT)
    xy, lifts, one, c_prev, fell = [], 0, 0, env._foot_contacts(), False
    for t in range(n):
        obs, _, term, _, info = env.step(act(obs))
        c = env._foot_contacts()
        lifts += int(np.sum(c & ~c_prev))
        one += int(c.sum() < 2)
        c_prev = c
        if t * DT >= QUIET_S - 20.0:
            xy.append(d.qpos[0:2].copy())
        if term:
            fell = True
            break
    xy = np.array(xy) if len(xy) else np.zeros((1, 2))
    sway = float(np.sqrt(np.mean(np.sum((xy - xy.mean(0)) ** 2, axis=1)))) * 100
    secs = (t + 1) * DT
    return dict(stood=not fell, secs=secs, sway_cm=sway, sway_L=sway / 100 / L * 100,
                steps_min=lifts / secs * 60, one_foot=one / (t + 1), stance_err_cm=env._stance_err() * 100)


def push_run(env, act, seed, ang, size):
    obs, _ = env.reset(seed=seed)
    d = env.data
    for _ in range(int(SETTLE_S / DT)):
        obs, _, term, _, _ = env.step(act(obs))
        if term:
            return dict(ok=False, fell=True, pre_fall=True, t_rec=np.nan, steps=0)
    yaw = env._yaw()
    a = yaw + ang
    d.qvel[0:2] += size * np.array([np.cos(a), np.sin(a)])
    env.last_push_step = env.steps
    c_prev, steps, good_since, n = env._foot_contacts(), 0, None, int(AFTER_S / DT)
    for t in range(n):
        obs, _, term, _, _ = env.step(act(obs))
        if term:
            return dict(ok=False, fell=True, pre_fall=False, t_rec=np.nan, steps=steps)
        c = env._foot_contacts()
        steps += int(np.sum(c & ~c_prev))
        c_prev = c
        if ok_now(env):
            good_since = t if good_since is None else good_since
        else:
            good_since = None
    held = good_since is not None and (n - good_since) * DT >= HOLD_S
    return dict(ok=held, fell=False, pre_fall=False, t_rec=good_since * DT if held else np.nan, steps=steps)


def job(args):
    run_dir, pool, base, name, L = args
    import torch
    torch.set_num_threads(1)
    from policy import load_policy
    act, _, cfg = load_policy(run_dir)
    env = make_env(cfg, pool, base, name)
    quiet = [quiet_run(env, act, 1000 + i, L) for i in range(QUIET_RUNS)]
    grid = {}
    for i, ang in enumerate(DIRS):
        for j, size in enumerate(SIZES):
            grid[(i, j)] = push_run(env, act, 2000 + 10 * i + j, ang, size)
    return run_dir, base, name, quiet, grid


def summarize(quiet, grid, L):
    succ = np.array([[grid[(i, j)]["ok"] for j in range(len(SIZES))] for i in range(len(DIRS))], float)
    per_size = succ.mean(0)

    def v_at(p):
        v = 0.0
        for j, s in enumerate(SIZES):
            if per_size[j] >= p:
                v = s
            else:
                break
        return v
    rec_t = [g["t_rec"] for g in grid.values() if g["ok"]]
    steps = [g["steps"] for g in grid.values() if g["ok"]]
    return dict(stood=sum(q["stood"] for q in quiet), sway_cm=np.mean([q["sway_cm"] for q in quiet]),
                sway_L=np.mean([q["sway_L"] for q in quiet]), steps_min=np.mean([q["steps_min"] for q in quiet]),
                one_foot=np.mean([q["one_foot"] for q in quiet]), stance_cm=np.mean([q["stance_err_cm"] for q in quiet]),
                auc=float(succ.mean()), v80=v_at(0.8), v50=v_at(0.5), v80_n=v_at(0.8) / np.sqrt(9.81 * L),
                per_size=per_size, per_dir=succ.mean(1), t_rec=np.mean(rec_t) if rec_t else np.nan,
                steps=np.mean(steps) if steps else np.nan,
                pre_fall=sum(g["pre_fall"] for g in grid.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--pool", default="bodies/bench")
    ap.add_argument("--bases", default=",".join(BASES))
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=None, help="save every number as json")
    args = ap.parse_args()
    bases = args.bases.split(",")
    bodies = []
    for f in sorted(Path(args.pool).glob("*.json")):
        meta = json.loads(f.read_text())
        if meta["base"] in bases:
            L = meta["variant"]["formula"]["leg_len_m"]
            bodies.append((meta["base"], f.stem, meta["variant"]["d"], L))
    assert bodies, f"no bench bodies in {args.pool} (build them first, see the top of this file)"
    names = {r: r.rstrip("/").split("/")[-1].replace("_backup", "") for r in args.runs}
    print(f"bench: {len(bodies)} bodies ({args.pool}), {len(args.runs)} policies; quiet {QUIET_RUNS} x {QUIET_S:.0f} s; "
          f"pushes {len(DIRS)} dirs x sizes {SIZES[0]}-{SIZES[-1]} m/s", flush=True)
    jobs = [(r, args.pool, b, n, L) for b, n, _, L in bodies for r in args.runs]
    res = {}
    with mp.Pool(args.procs) as pool:
        for run_dir, base, name, quiet, grid in pool.imap_unordered(job, jobs):
            L = next(L for b, n, _, L in bodies if n == name)
            s = summarize(quiet, grid, L)
            res[(run_dir, name)] = s
            print(f"  ... {name:10s} {names[run_dir]:18s} quiet {s['stood']}/{QUIET_RUNS}  sway {s['sway_cm']:4.1f} cm  "
                  f"steps/min {s['steps_min']:5.1f}  | push AUC {s['auc']:4.0%}  V80 {s['v80']:.1f}  V50 {s['v50']:.1f} m/s",
                  flush=True)

    print("\n================ RESULTS (per robot: real body d=0 | mean over the 4 held-out variants) ================")
    hdr = (f"{'robot':8s} {'policy':18s} {'body':5s} {'quiet':>5s} {'sway cm':>7s} {'sway %L':>7s} {'steps/min':>9s} "
           f"{'1-foot':>6s} {'stance cm':>9s} {'AUC':>5s} {'V80':>4s} {'V50':>4s} {'V80/sqrt(gL)':>12s} {'rec s':>5s} {'steps':>5s}")
    print(hdr)
    agg = {r: [] for r in args.runs}
    for base in bases:
        for r in args.runs:
            rows = [(d, res[(r, n)]) for b, n, d, _ in bodies if b == base]
            for label, sel in (("real", [s for d, s in rows if d == 0]), ("vars", [s for d, s in rows if d > 0])):
                if not sel:
                    continue
                m = lambda k: np.nanmean([s[k] for s in sel])
                q = sum(s["stood"] for s in sel)
                print(f"{base:8s} {names[r]:18s} {label:5s} {q:2d}/{QUIET_RUNS * len(sel):<2d} {m('sway_cm'):7.1f} "
                      f"{m('sway_L'):7.2f} {m('steps_min'):9.1f} {m('one_foot'):6.0%} {m('stance_cm'):9.1f} "
                      f"{m('auc'):5.0%} {m('v80'):4.1f} {m('v50'):4.1f} {m('v80_n'):12.2f} {m('t_rec'):5.1f} {m('steps'):5.1f}")
            agg[r] += [s for _, s in rows]
        print()
    print("push success by size (all bodies), " + " ".join(f"{s:4.1f}" for s in SIZES) + " m/s")
    for r in args.runs:
        ps = np.mean([s["per_size"] for s in agg[r]], 0)
        print(f"  {names[r]:18s} " + " ".join(f"{p:4.0%}" for p in ps))
    print("push success by direction (all bodies), " + " ".join(f"{n:>6s}" for n in DIR_NAMES))
    for r in args.runs:
        pd = np.mean([s["per_dir"] for s in agg[r]], 0)
        print(f"  {names[r]:18s} " + " ".join(f"{p:6.0%}" for p in pd))
    print("\nOVERALL (mean over all bench bodies)")
    for r in args.runs:
        a = agg[r]
        print(f"  {names[r]:18s} quiet stood {sum(s['stood'] for s in a)}/{QUIET_RUNS * len(a)}  "
              f"steps/min {np.mean([s['steps_min'] for s in a]):5.1f}  push AUC {np.mean([s['auc'] for s in a]):4.0%}  "
              f"V80 {np.mean([s['v80'] for s in a]):.2f} m/s  V50 {np.mean([s['v50'] for s in a]):.2f} m/s", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps([dict(run=r, body=n, **{k: (v.tolist() if isinstance(v, np.ndarray) else
                                                                        float(v)) for k, v in s.items()})
                                              for (r, n), s in res.items()], indent=1))
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
