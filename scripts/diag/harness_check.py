"""§5.82 Does the support harness work? Per robot: stand 3 s, step 4 s, stand 3 s, step 4 s, stand 3 s (17 s), with the
leg bend of the rhythm scripted on top of the policy while stepping. 3 starts, with the harness and without it.
Good = no fall, support 0 while standing, support on while stepping.
    .venv/bin/python -u scripts/diag/harness_check.py runs/ppo_walk_v1_best [robots]"""
import sys

import numpy as np

sys.path.insert(0, ".")
from policy import load_policy
from stand_env import AsimovStandEnv

run = sys.argv[1]
robots = (sys.argv[2] if len(sys.argv) > 2 and sys.argv[2][0] != "-" else "asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite,r1,t1,op3").split(",")
act, _, cfg = load_policy(run)
a, sd = cfg["args"], np.array([1.0, -1.0])
PLAN = [(3, False), (4, True), (3, False), (4, True), (3, False)]
total = {1.0: 0, 0.0: 0}
bad = []
for robot in robots:
    for H in ((1.0,) if "--on" in sys.argv else (1.0, 0.0)):
        e = AsimovStandEnv(task="recover9", push_prob=0.0, init_noise=0.02, action_limit=cfg["action_limit"], robot=robot,
                           history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=cfg["priv"],
                           joint_limits=cfg["joint_limits"])
        e.set_stance({robot: e.ideal_stance()})
        e.set_angle_language(True)
        e.set_foot_level(a["foot_level"], 0.5, bool(a.get("foot_level_roll")))
        e.set_walk(True, clock=bool(a.get("walk_clock")))
        e.set_harness({robot: H})
        e.max_steps = 10 ** 6
        ok, fells, stand_f, step_f, lift, made, asked = 0, [], 0.0, [], 0.0, 0, 0
        rel = []
        for seed in range(3):
            e.set_command([0, 0, 0], stepping=False)
            obs, term, t = e.reset(seed=seed)[0], False, 0
            Mg, J = 9.81 * float(e.model.body_subtreemass[1]), e._flex_idx()
            for secs, step in PLAN:
                let_go = False
                e.set_command([0, 0, 0], stepping=step)
                for k in range(int(secs / 0.02)):
                    u = np.array(act(obs), copy=True)
                    if step:
                        b = sd * e.step_bend() / 0.25
                        u[J["knee"]] += b
                        u[J["hip_pitch"]] -= 0.5 * b
                        u[J["ankle_pitch"]] -= 0.5 * b
                    obs, _, term, _, _ = e.step(u)
                    t += 1
                    f = np.abs(e.data.xfrc_applied[1])
                    if step:
                        step_f.append(100 * f[2] / Mg)
                        lift = max(lift, max(e.data.xpos[b_][2] - z for b_, z in zip(e.foot_bodies, e._foot_z0)))
                    elif e.h_now == 0:                         # after the release
                        stand_f = max(stand_f, float(f.max()))
                    if not step and e._h_hold == -1.0 and not let_go and t > 160:
                        let_go = True
                        off = 100 * (e._com_offset() - e._com_ref)
                        rel.append(f"{k * 0.02:.1f}s(lean {off[0]:+.0f},{off[1]:+.0f}cm)")
                    if term:
                        break
                if term:
                    fells.append(f"{t * 0.02:.1f}s {'step' if step else 'stand'}")
                    break
            ok += not term
            made += e._steps_made; asked += e._steps_asked
        total[H] += ok
        if H and (ok < 3 or stand_f > 0):
            bad.append(robot)
        print(f"{robot:9s} harness {'ON ' if H else 'OFF'} | stayed up {ok}/3 | steps {made}/{asked} | highest foot {100 * lift:4.1f} cm | "
              f"force while standing {stand_f:.1f} N | lift force while stepping {np.mean(step_f) if step_f else 0:3.0f}% of weight"
              + (f" | let go after {' '.join(rel)}" if rel else "") + (f" | fell at {', '.join(fells)}" if fells else ""), flush=True)
n = 3 * len(robots)
print(f"\nTOTAL stayed up: harness ON {total[1.0]}/{n}{'' if '--on' in sys.argv else f', OFF {total[0.0]}/{n}'}. Problems with harness ON: {', '.join(bad) or 'none'}", flush=True)
