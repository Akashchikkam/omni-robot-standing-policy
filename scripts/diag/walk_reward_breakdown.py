"""What does walking training pay for? (§5.79) For a robot told to walk forward, the walking reward split into its
parts, averaged over 6 s: (a) the policy as tested (no noise), (b) the policy with its training noise (what training
sees), (c) a robot that just holds its stand pose. Also speed reached, steps/s, falls.
    .venv/bin/python -u scripts/diag/walk_reward_breakdown.py runs/X robot[,robot] [forward body units]"""
import os, sys

import numpy as np
import torch

sys.path.insert(0, ".")
from policy import load_policy
from stand_env import AsimovStandEnv

run, robots = sys.argv[1], sys.argv[2].split(",")
fwd = float(sys.argv[3]) if len(sys.argv) > 3 else 0.15     # 0 = step in place (§5.79)
act, _, cfg = load_policy(run)
a = cfg["args"]
std = float(np.exp(torch.load(f"{run}/trainer_state.pt", weights_only=False)["log_std"]).mean())
for robot in robots:
    modes = ("policy, no noise", f"policy + training noise {std:.2f}", "just holds stand pose", "policy + scripted leg bend")
    for mode in (modes[:1] if "--policy-only" in sys.argv else modes):
        e = AsimovStandEnv(task="recover9", push_prob=0.0, init_noise=0.0, action_limit=cfg["action_limit"], robot=robot,
                           history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=cfg["priv"],
                           joint_limits=cfg["joint_limits"])
        e.set_stance({robot: e.ideal_stance()})
        e.set_angle_language(True)
        e.set_foot_level(a["foot_level"], 0.5, bool(a.get("foot_level_roll")))
        e.set_walk(True, clock=bool(a.get("walk_clock")))
        e.set_command([fwd, 0, 0], stepping=(fwd == 0))
        if os.environ.get("HARNESS"):                    # support harness strength for every robot (training aid)
            e.set_harness({robot: float(os.environ["HARNESS"])})
        rng = np.random.default_rng(0)
        terms, total, vs, lands, prev, fell = [], [], [], 0, None, None
        for seed in range(3):
            obs = e.reset(seed=seed)[0]
            for t in range(300):
                if mode.startswith("just"):
                    u = np.zeros(13, np.float32)
                else:
                    u = act(obs)
                    if "noise" in mode and "no noise" not in mode:
                        u = u + std * rng.standard_normal(13)
                    if "scripted" in mode:                      # add the rhythm's bend (rad -> action units, 0.25 rad/unit)
                        J, bend, sd = e._flex_idx(), e.step_bend(), np.array([1.0, -1.0])
                        u = np.array(u, copy=True)
                        u[J["knee"]] += sd * bend / 0.25
                        u[J["hip_pitch"]] -= sd * 0.5 * bend / 0.25
                        u[J["ankle_pitch"]] -= sd * 0.5 * bend / 0.25     # keeps the lifted sole about level
                obs, r, term, _, _ = e.step(u)
                total.append(r)
                if getattr(e, "_walk_terms", None):
                    terms.append(e._walk_terms)
                c = e._foot_contacts()
                if prev is not None:
                    lands += int(np.sum(c & ~prev))
                prev = c
                vs.append(e._body_velocity()[0])
                if term:
                    fell = (fell or 0) + 1
                    break
        mean = {k: np.mean([x[k] for x in terms]) for k in terms[0]} if terms else {}
        print(f"{robot:7s} {mode:32s} reward/step {np.mean(total):+5.2f} | speed {np.mean(vs):+.3f} of {fwd} | "
              f"{lands / (len(total) * 0.02):.1f} steps/s | falls {fell or 0}/3 | "
              + "  ".join(f"{k} {v:+.2f}" for k, v in mean.items()), flush=True)
