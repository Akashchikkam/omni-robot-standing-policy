"""Where does the recover8 reward go? Per training robot, under the TRAINING conditions of a run (its pool, its
curriculum difficulty, pushes, bad starts, quiet episodes, randomized body), split every step's reward into its parts
and report the share of time each "quiet standing" condition holds (both feet down, pelvis still, feet in place).

    .venv/bin/python -u reward_breakdown.py runs/ppo_proper_v1_part3_backup 2>&1 | tee logs/reward_breakdown_proper_v1.log
"""
import argparse
import multiprocessing as mp

import numpy as np

BASES = ["asimov", "g1fast", "h1", "n1", "apollo"]


def study(job):
    run, pool, base, beta, n_eps, fall_pen = job
    import torch
    torch.set_num_threads(1)
    from policy import load_policy
    from stand_env import AsimovStandEnv
    from train import RANDOMIZE
    act, _, cfg = load_policy(run)
    a = cfg["args"]
    env = AsimovStandEnv(task="recover8", action_limit=cfg["action_limit"], robot="asimov", randomize=RANDOMIZE,
                         history=cfg["history"], history_stride=cfg["history_stride"], feel=True, priv=False,
                         joint_limits=None)
    env.set_body_pool(pool, [base], 4)
    env.set_beta({base: beta})
    env.set_episode_seconds(a.get("episode_s", 40.0))
    env.set_mid_change(a.get("mid_change", 0.002))
    env.set_push_by_height(True)
    env.set_push(a.get("push_prob", 0.004), a.get("push_speed", 0.6))
    env.set_quiet_frac(a.get("quiet_frac", 0.4))
    env.set_bad_start(a.get("bad_start", 0.3), 0.4, True)
    env.set_feet_fix(0.0, 0.0)
    env.set_posture_weights(2.0, 2.0, 2.0)
    env.set_fall_penalty(fall_pen)

    rec = []
    orig = env._proper_stand_reward

    def wrapped(tilt2, dz, pose_err, jvel, torque, action, contact, foot_speed2, step_rew, corrective, speed2):
        settled = np.clip((env.steps - env.last_push_step - 50) / 50.0, 0.0, 1.0)
        up = np.exp(-tilt2 / 0.02) * np.exp(-dz ** 2 / 0.002)
        both = float(contact.all())
        still = np.exp(-speed2 / 0.01)
        err = env._stance_err()
        stance = np.exp(-err / 0.10)
        pose = np.exp(-np.sum(pose_err ** 2) / 1.0)
        quiet = both * still * stance * (0.5 + 0.5 * pose)
        r = orig(tilt2, dz, pose_err, jvel, torque, action, contact, foot_speed2, step_rew, corrective, speed2)
        rec.append(dict(r=r, up_r=0.3 * up, quiet_r=2.5 * up * settled * quiet,
                        push_r=(1 - settled) * (0.5 * up + 3.0 * step_rew), corr_r=corrective,
                        slide_r=-0.5 * float(np.sum(contact * foot_speed2)),
                        smooth_r=-0.05 * float(np.sum((action - env.last_action) ** 2)),
                        effort_r=-1e-4 * float(np.sum(jvel ** 2)) - 1e-5 * float(np.sum(torque ** 2)),
                        settled=settled, both=both, still=still, stance=stance, pose=pose, err_cm=err * 100,
                        speed=np.sqrt(speed2), quiet=quiet))
        return r
    env._proper_stand_reward = wrapped

    eps = []
    for i in range(n_eps):
        obs, _ = env.reset(seed=7000 + i)
        rec.clear()
        done, info = False, {}
        while not done:
            obs, r, term, trunc, info = env.step(act(obs))
            done = term or trunc
        R = {k: np.array([x[k] for x in rec]) for k in rec[0]}
        eps.append(dict(secs=len(rec) * 0.02, fell=bool(info.get("fell")), bad_start=bool(env.started_bad),
                        quiet_ep=bool(env.quiet), d=float(env.body_d), **{k: float(v.mean()) for k, v in R.items()},
                        ret=float(R["r"].sum()) - (fall_pen if info.get("fell") else 0.0)))
    return base, beta, eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--procs", type=int, default=5)
    args = ap.parse_args()
    import json
    import torch
    from pathlib import Path
    cfg = json.loads((Path(args.run) / "config.json").read_text())
    st = torch.load(Path(args.run) / "trainer_state.pt", map_location="cpu", weights_only=False)
    pool, fall_pen = cfg["args"]["pool"], cfg["args"].get("fall_pen", 50.0)
    jobs = [(args.run, pool, b, st["beta"].get(b, 0.0), args.episodes, fall_pen) for b in BASES]
    print(f"{args.run}: pool {pool}, fall penalty {fall_pen}, {args.episodes} episodes per robot, training conditions",
          flush=True)
    parts = ["up_r", "quiet_r", "push_r", "corr_r", "slide_r", "smooth_r", "effort_r"]
    conds = ["settled", "both", "still", "stance", "pose", "quiet"]
    with mp.Pool(args.procs) as pool_:
        for base, beta, eps in pool_.imap(study, jobs):
            m = lambda k, sel=eps: np.mean([e[k] for e in sel])
            w = lambda k: np.sum([e[k] * e["secs"] for e in eps]) / np.sum([e["secs"] for e in eps])   # per step
            stood = [e for e in eps if not e["fell"]]
            print(f"\n=== {base} (difficulty {beta:.1f}): stood {len(stood)}/{len(eps)}, mean {m('secs'):.1f} s, "
                  f"bad start {sum(e['bad_start'] for e in eps)}, quiet episodes {sum(e['quiet_ep'] for e in eps)}")
            print("  reward per step   total {:+.2f} = ".format(w("r")) +
                  "  ".join(f"{p[:-2]} {w(p):+.2f}" for p in parts))
            print("  time-avg factor   " + "  ".join(f"{c} {w(c):.2f}" for c in conds) +
                  f"  | stance err {w('err_cm'):.1f} cm, pelvis speed {w('speed'):.3f} m/s")
            for tag, sel in (("stood", stood), ("fell", [e for e in eps if e["fell"]])):
                if sel:
                    print(f"  {tag:5s} n={len(sel):2d}  secs {m('secs', sel):4.1f}  reward/step {m('r', sel):+.2f}  "
                          f"quiet {m('quiet', sel):.2f}  stance err {m('err_cm', sel):4.1f} cm  d {m('d', sel):.2f}  "
                          f"return {m('ret', sel):+.0f}")


if __name__ == "__main__":
    main()
