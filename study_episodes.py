"""Good vs bad episodes, per training robot.

For every training robot: run many episodes under the TRAINING conditions (body pool up to that robot's difficulty,
random pushes, bad starts, quiet episodes, randomized mass/friction/motors; no harness). Then club the episodes that
stood the full time ("good") and the ones that fell ("bad") and compare them:
  * body: difficulty d and the formula numbers of the body (mass, leg length, foot length, hip spacing, motor
    strength/stiffness in body units)
  * start: bad start or not, pushes
  * behaviour: centre of mass over the feet (forward / sideways, in leg lengths), lean, feet width change, sliding,
    drift, turning, action jitter, motors at their torque limit (hip / knee / ankle), feet leaving the floor
  * falls: direction, when (early / mid / late), right after a push or not, push direction vs fall direction,
    and what the last second before the fall looked like
The biggest good-vs-bad differences are listed first ("effect" = difference in pooled standard deviations).

    .venv/bin/python -u study_episodes.py runs/ppo_harness_v2_backup 2>&1 | tee logs/study_episodes_harness_v2.log
"""
import argparse
import collections
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

BASES = ["asimov", "g1fast", "h1", "n1", "berkeley", "apollo"]
HIP, KNEE, ANKLE = [0, 1, 2, 6, 7, 8], [3, 9], [4, 5, 10, 11]
FORMULA = ["mass_kg", "leg_len_m", "foot_len_L", "hip_w_L", "thigh", "arms", "hip_tau", "knee_tau", "ankle_tau",
           "hip_kp", "knee_kp", "ankle_kp"]


def heading(d):
    R = d.xmat[1].reshape(3, 3)
    f = R[:, 0].copy()
    f[2] = 0
    f /= np.linalg.norm(f) + 1e-9
    return f, np.array([-f[1], f[0], 0.0]), R[:, 2]


def run_episode(env, act, seed, L):
    obs, _ = env.reset(seed=seed)
    m, d = env.model, env.data
    fr = m.actuator_forcerange[env.pol_act, 1]
    valid = env.valid > 0
    rec = collections.defaultdict(list)
    acts, info, done = [], {}, False
    c_prev, flips, lost_first = env._foot_contacts(), 0, None
    while not done:
        a = act(obs)
        acts.append(np.asarray(a, float)[:12].copy())
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
        fwd, left, up = heading(d)
        feet = np.array([d.xpos[b] for b in env.foot_bodies])
        com = d.subtree_com[1] - feet.mean(0)
        sat = np.abs(d.actuator_force[env.pol_act]) >= 0.95 * np.maximum(fr, 1e-6)
        sat = sat & valid
        c = env._foot_contacts()
        flips += int(np.sum(c & ~c_prev))
        if lost_first is None and not c.all() and c_prev.all():
            lost_first = "left" if not c[0] else "right"
        c_prev = c
        rec["com_f"].append(com @ fwd / L)
        rec["com_s"].append(com @ left / L)
        rec["vel_f"].append(d.qvel[0:3] @ fwd)
        rec["vel_s"].append(d.qvel[0:3] @ left)
        rec["lean_f"].append(np.degrees(np.arcsin(np.clip(up @ fwd, -1, 1))))
        rec["lean_s"].append(np.degrees(np.arcsin(np.clip(up @ left, -1, 1))))
        rec["height"].append(d.qpos[2] / env.pelvis_z0)
        rec["sat_hip"].append(sat[HIP].mean())
        rec["sat_knee"].append(sat[KNEE].mean())
        rec["sat_ankle"].append(sat[ANKLE].mean())
        rec["contacts"].append(c.sum())
    bh = info.get("behaviour", {})
    r = {k: np.array(v) for k, v in rec.items()}
    n = len(r["com_f"])
    A = np.array(acts)
    secs = n * 0.02
    e = dict(secs=secs, fell=bh.get("fell"), stood=not info.get("fell", False),
             width_cm=bh.get("width_cm", 0), slide_cm=bh.get("slide_cm", 0) / max(secs, 1) * 40,
             drift_cm=bh.get("drift_cm", 0), turn_deg=bh.get("turn_deg", 0), max_tilt=bh.get("max_tilt", 0),
             d=env.body_d, body=env.body_name, bad_start=bool(env.started_bad), quiet=bool(env.quiet),
             pushes=len(env.push_log), flips_per_10s=flips / max(secs, 0.02) * 10,
             jitter=float(np.mean(np.abs(np.diff(A, axis=0)))) if len(A) > 1 else 0.0)
    v = env.body_var
    for k in ("scale", "mass", "upper", "kp", "torque", "foot"):
        e["var_" + k] = v.get(k, 1.0)
    for k in FORMULA:
        e["body_" + k] = v.get("formula", {}).get(k, np.nan)
    w2 = min(n, 100)                                   # first 2 s
    for k in ("com_f", "com_s", "lean_f", "lean_s"):
        e["start_" + k] = float(np.mean(r[k][:w2]))
        e["mean_abs_" + k] = float(np.mean(np.abs(r[k])))
    for k in ("sat_hip", "sat_knee", "sat_ankle", "height"):
        e["mean_" + k] = float(np.mean(r[k]))
    e["one_foot_share"] = float(np.mean(r["contacts"] < 2))
    if not e["stood"]:                                 # the last second before the fall
        w = slice(max(0, n - 50), n)
        for k in ("com_f", "com_s", "vel_f", "vel_s", "sat_hip", "sat_knee", "sat_ankle", "height"):
            e["last1s_" + k] = float(np.mean(r[k][w]))
        e["foot_lifted_first"] = lost_first
        e["time_class"] = "early <3s" if secs < 3 else "mid 3-15s" if secs < 15 else "late >15s"
        last = [p for p in env.push_log if (n - p[0]) * 0.02 <= 1.5]
        e["push_before_fall"] = bool(last)
        if last:
            dv = last[-1][1]
            fall = np.array([up[0], up[1]])
            if np.linalg.norm(fall) > 1e-6 and np.linalg.norm(dv) > 1e-6:
                ang = np.degrees(np.arccos(np.clip(fall @ dv / np.linalg.norm(fall) / np.linalg.norm(dv), -1, 1)))
                e["fall_vs_push"] = "with push" if ang < 60 else "against push" if ang > 120 else "sideways to push"
    return e


def study_robot(args_tuple):
    run, pool, base, beta, n_eps, seconds, harness = args_tuple
    torch.set_num_threads(1)
    from policy import load_policy
    from stand_env import AsimovStandEnv
    from train import RANDOMIZE
    act, _, cfg = load_policy(run)
    a = cfg["args"]
    env = AsimovStandEnv(task="recover7", action_limit=cfg["action_limit"], robot="asimov", randomize=RANDOMIZE,
                         history=cfg["history"], history_stride=cfg["history_stride"], feel=True, priv=False,
                         joint_limits=None)
    env.set_body_pool(pool, [base], 4)
    env.set_beta({base: beta})
    env.set_episode_seconds(seconds)
    env.set_mid_change(a.get("mid_change", 0.002))
    env.set_push_by_height(True)
    env.set_push(a.get("push_prob", 0.004), a.get("push_speed", 0.6))
    env.set_quiet_frac(a.get("quiet_frac", 0.4))
    env.set_bad_start(a.get("bad_start", 0.3), 0.4, True)
    env.set_feet_fix(0.0, 0.0)
    env.set_posture_weights(2.0, 2.0, 2.0)
    if harness:
        env.set_harness({base: harness})
    L = json.load(open(next(Path(pool).glob(f"{base}_00.json"))))["variant"]["formula"]["leg_len_m"]
    return base, [run_episode(env, act, 5000 + i, L) for i in range(n_eps)]


def effect(g, b):
    g, b = np.asarray(g, float), np.asarray(b, float)
    g, b = g[~np.isnan(g)], b[~np.isnan(b)]
    if len(g) < 2 or len(b) < 2:
        return np.nan, np.nanmean(g) if len(g) else np.nan, np.nanmean(b) if len(b) else np.nan
    s = np.sqrt((g.var(ddof=1) + b.var(ddof=1)) / 2) + 1e-9
    return (b.mean() - g.mean()) / s, g.mean(), b.mean()


NICE = {"d": "body difficulty d", "secs": "seconds", "width_cm": "feet width change cm", "slide_cm": "feet slide cm/40s",
        "drift_cm": "drift cm", "turn_deg": "turn deg", "max_tilt": "max tilt deg", "pushes": "pushes",
        "flips_per_10s": "foot lift-offs /10s", "jitter": "action jitter", "one_foot_share": "time on one foot",
        "start_com_f": "start: CoM fwd of feet (L)", "start_com_s": "start: CoM left of feet (L)",
        "start_lean_f": "start: lean fwd deg", "start_lean_s": "start: lean left deg",
        "mean_abs_com_f": "|CoM fwd offset| (L)", "mean_abs_com_s": "|CoM side offset| (L)",
        "mean_abs_lean_f": "|lean fwd| deg", "mean_abs_lean_s": "|lean side| deg", "mean_height": "pelvis height ratio",
        "mean_sat_hip": "hip motors at limit", "mean_sat_knee": "knee motors at limit",
        "mean_sat_ankle": "ankle motors at limit", "bad_start": "bad start", "quiet": "quiet (no push) episode"}


def report(base, eps, beta, out):
    good = [e for e in eps if e["stood"]]
    bad = [e for e in eps if not e["stood"]]
    p = lambda *s: (print(*s, flush=True), out.append(" ".join(map(str, s))))
    p(f"\n=== {base}: {len(eps)} episodes (bodies d <= {beta:.1f}) | GOOD stood full time {len(good)} | BAD fell {len(bad)}")
    if bad:
        p("  falls by direction: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(e['fell'] for e in bad).most_common()))
        p("  falls by time:      " + ", ".join(f"{k} {v}" for k, v in collections.Counter(e['time_class'] for e in bad).most_common()))
        pb = sum(e["push_before_fall"] for e in bad)
        p(f"  falls <=1.5 s after a push: {pb}/{len(bad)}"
          + ("  (" + ", ".join(f"{k} {v}" for k, v in collections.Counter(e.get('fall_vs_push') for e in bad if e.get('fall_vs_push')).most_common()) + ")" if pb else ""))
        p("  falls after a bad start: " + f"{sum(e['bad_start'] for e in bad)}/{len(bad)}"
          + f"  (good episodes with a bad start: {sum(e['bad_start'] for e in good)}/{len(good)})")
        lf = collections.Counter(e["foot_lifted_first"] for e in bad if e["foot_lifted_first"])
        if lf:
            p("  foot that left the floor first (falls): " + ", ".join(f"{k} {v}" for k, v in lf.items()))
    if not good or not bad:
        p("  (only one group: no good-vs-bad comparison)")
        return
    keys = [k for k in good[0] if isinstance(good[0][k], (int, float, bool, np.floating)) and k not in ("stood", "secs")]
    rows = []
    for k in keys:
        ef, gm, bm = effect([float(e.get(k, np.nan)) for e in good], [float(e.get(k, np.nan)) for e in bad])
        if not np.isnan(ef):
            rows.append((abs(ef), ef, k, gm, bm))
    rows.sort(reverse=True)
    p(f"  {'what (biggest good-vs-bad differences first)':44s} {'GOOD':>9s} {'BAD':>9s} {'effect':>7s}")
    for _, ef, k, gm, bm in rows[:16]:
        name = NICE.get(k, k.replace("body_", "body: ").replace("var_", "variant: "))
        p(f"  {name:44s} {gm:9.3f} {bm:9.3f} {ef:+7.2f}")
    p("  BAD episodes by fall direction, last second before the fall (CoM in leg lengths, velocity m/s):")
    for dname in sorted({e["fell"] for e in bad}):
        grp = [e for e in bad if e["fell"] == dname]
        mm = lambda k: np.mean([e[k] for e in grp])
        p(f"    {dname:8s} n={len(grp):2d}  at {mm('secs'):5.1f}s  CoM fwd {mm('last1s_com_f'):+.3f} side {mm('last1s_com_s'):+.3f}  "
          f"vel fwd {mm('last1s_vel_f'):+.2f} side {mm('last1s_vel_s'):+.2f}  height {mm('last1s_height'):.2f}  "
          f"at limit hip {mm('last1s_sat_hip'):.0%} knee {mm('last1s_sat_knee'):.0%} ankle {mm('last1s_sat_ankle'):.0%}  "
          f"feet width {mm('width_cm'):+.1f} cm  d {mm('d'):.2f}")
    top = [r for r in rows[:5]]
    p("  reading: bad episodes differ most in " + "; ".join(
        f"{NICE.get(k, k)} ({'higher' if ef > 0 else 'lower'} when failing)" for _, ef, k, _, _ in top))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--pool", default="bodies/pool_f1")
    ap.add_argument("--bases", default=",".join(BASES))
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--beta", type=float, default=None, help="same difficulty for every robot (default: from training)")
    ap.add_argument("--harness", type=float, default=0.0, help="study with the support harness on (default off)")
    args = ap.parse_args()
    from robots import UNSEEN
    bases = [b for b in args.bases.split(",") if b]
    assert not set(bases) & set(UNSEEN), "only training robots are studied"
    st = torch.load(Path(args.run) / "trainer_state.pt", map_location="cpu", weights_only=False)
    beta = {b: (args.beta if args.beta is not None else float(st.get("beta", {}).get(b, 1.0))) for b in bases}
    beta = {b: max(v, 0.0) for b, v in beta.items()}
    print(f"policy {args.run} | {args.episodes} episodes x {args.seconds:.0f} s per robot, training conditions, "
          f"harness {'%.2f' % args.harness if args.harness else 'off'} | difficulty {beta}", flush=True)
    jobs = [(args.run, args.pool, b, beta[b], args.episodes, args.seconds, args.harness) for b in bases]
    out, allrows = [], {}
    with mp.get_context("spawn").Pool(min(len(jobs), 6)) as pool:
        for base, eps in pool.imap(study_robot, jobs):
            allrows[base] = eps
            report(base, eps, beta[base], out)
    name = Path(args.run).name.replace("_backup", "")
    Path("logs").mkdir(exist_ok=True)
    json.dump(allrows, open(f"logs/study_episodes_{name}.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nsaved logs/study_episodes_{name}.json (every episode, every number)", flush=True)


if __name__ == "__main__":
    main()
