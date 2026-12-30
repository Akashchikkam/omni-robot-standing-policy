"""§5.83 Test of the built-in step table (pitch only), no training: 3 s standing, 6 s stepping in place.
For each robot: policy off / on, harness on / off. Prints the angles reached (angle language, 180 = straight), foot
lift, sole and pelvis tilt, where the CoM is when a foot is up, steps made, falls.
    .venv/bin/python -u scripts/diag/step_table_check.py runs/ppo_walk_v1_best [robots]"""
import sys

import numpy as np

sys.path.insert(0, ".")
from policy import load_policy
from stand_env import AsimovStandEnv

SD = np.array([1.0, -1.0])


def make(robot, cfg, harness):
    a = cfg["args"]
    e = AsimovStandEnv(task="recover9", push_prob=0.0, init_noise=0.0, action_limit=cfg["action_limit"], robot=robot,
                       history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=cfg["priv"],
                       joint_limits=cfg["joint_limits"])
    if a.get("body_setup"):
        e.set_body_setup(True)
    e.set_stance({robot: e.ideal_stance()})
    e.set_angle_language(True)
    e.set_foot_level(a["foot_level"], 0.5, bool(a.get("foot_level_roll")))
    e.set_walk(True, clock=bool(a.get("walk_clock")))
    e.set_step_motion(True, a.get("weight_first", False), a.get("own_shift", False), a.get("shift_roll", False), a.get("land_wide", 0.0))
    e.set_step_pay(a.get("wait_free", False), a.get("fall_pen_step"))
    e.set_walk_table(a.get("walk_table", False), a.get("speed_line", False))
    if a.get("catch"):
        e.set_catch(a["catch"])
    if a.get("side_steps"):
        e.set_side_steps(a["side_steps"])
    if a.get("step_w"):
        e.set_step_way(a["step_w"])
    e.set_formula(a.get("formula", 1.0))
    e.set_harness({robot: harness})
    e.set_command([0, 0, 0], stepping=False)
    return e


def angles(e):
    """hip, knee, ankle pitch (left, right) in degrees, 180 = straight, ankle 90 = square."""
    J = e._flex_idx()
    f = lambda j: np.degrees(SD * e.sign[J[j]] * e.data.qpos[e.pol_qadr[J[j]]])
    return np.array([180 + f("hip_pitch"), 180 - f("knee"), 90 + f("ankle_pitch")])


def run(e, act, use_policy, on_step=None):
    obs, rows, fell = e.reset(seed=0)[0], [], None
    half = 50 * abs(e.data.xpos[e.foot_bodies[0]][1] - e.data.xpos[e.foot_bodies[1]][1])
    if not use_policy:
        e.set_command([0, 0, 0], stepping=True)
    for t in range(450):
        if t == 150:
            e.set_command([0, 0, 0], stepping=True)
        obs, _, term, _, _ = e.step(act(obs) if use_policy else np.zeros(13, np.float32))
        d = e.data
        if on_step:
            on_step(e, t)
        if term:
            fell = (t + 1 - (150 if use_policy else 0)) * 0.02
            break
        if t >= 200:
            tilt = [np.degrees(np.arccos(np.clip((d.xmat[b].reshape(3, 3) @ n)[2], -1, 1))) for b, n in zip(e.foot_bodies, e._sole_n)]
            pel = np.degrees(np.arccos(np.clip(d.xmat[1].reshape(3, 3)[2, 2], -1, 1)))
            rows.append(np.r_[e.phase, angles(e).ravel(), [100 * (d.xpos[b][2] - z) for b, z in zip(e.foot_bodies, e._foot_z0)],
                              tilt, pel, 100 * (e._com_offset()[1] - e._com_ref[1])])
    return np.array(rows), fell, half


if __name__ == "__main__":
    act, _, cfg = load_policy(sys.argv[1])
    robots = (sys.argv[2] if len(sys.argv) > 2 else "asimov,g1fast,h1,n1,apollo,h1_2,h2,adam_lite").split(",")
    for robot in robots:
        for use_policy, H in ((False, 1.0), (True, 1.0), (True, 0.0)):
            e = make(robot, cfg, H)
            R, fell, half = run(e, act, use_policy)
            line = f"{robot:9s} policy {'on ' if use_policy else 'off'} harness {'on ' if H else 'off'} | steps {e._steps_made:2d}/{e._steps_asked:2d}"
            if len(R):
                L, Q = R[(R[:, 0] > 0.15) & (R[:, 0] < 0.3)], R[(R[:, 0] > 0.65) & (R[:, 0] < 0.8)]   # left / right foot up
                if len(L) and len(Q):
                    k = lambda x, i: x[:, i].mean()
                    line += (f" | lifting leg hip/knee/ankle L {k(L,1):.0f}/{k(L,3):.0f}/{k(L,5):.0f} R {k(Q,2):.0f}/{k(Q,4):.0f}/{k(Q,6):.0f}"
                             f" | foot L {k(L,7):.1f} R {k(Q,8):.1f} cm, sole tilt {k(L,9):.0f}/{k(Q,10):.0f} deg | standing knee {k(Q,3):.0f}/{k(L,4):.0f}"
                             f" | pelvis tilt {R[:,11].max():.0f} deg | CoM to standing foot {(-k(L,12)+k(Q,12))/2:+.1f} of {half:.0f} cm")
            print(line + (f" | FELL after {fell:.1f} s of stepping" if fell else " | stayed up"), flush=True)
