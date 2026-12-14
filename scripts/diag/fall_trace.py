import sys, os, numpy as np
sys.path.insert(0, os.getcwd())
import scene
from policy import load_policy
from stand_env import AsimovStandEnv, ACTION_SCALE
robot = sys.argv[1]
act, _, cfg = load_policy("runs/ppo_mix_v1_backup"); a = cfg["args"]
kw = dict(history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=cfg["priv"], joint_limits=cfg["joint_limits"])
e = AsimovStandEnv(task="recover9", push_prob=0.0, init_noise=0.0, action_limit=cfg["action_limit"], robot=robot, **kw)
e.set_stance({robot: e.ideal_stance()}); e.set_angle_language(True); e.set_foot_level(0.1, 0.5, True)
m = e.model
idx = {j: scene.POLICY_JOINTS.index(f"left_{j}_joint") for j in ("hip_pitch", "knee", "ankle_pitch")}
M = m.body_subtreemass[1]; L = e.pelvis_z0
print(f"### {robot}: {M:.0f} kg; knee kp {m.actuator_gainprm[e.pol_act[idx['knee']],0]:.0f} Nm/rad, limit {m.actuator_forcerange[e.pol_act[idx['knee']],1]:.0f} Nm; action limit +-{cfg['action_limit']*ACTION_SCALE:.2f} rad")
obs = e.reset(seed=0)[0]; d = e.data
for t in range(250):
    act_v = act(obs)
    obs, _, term, _, _ = e.step(act_v)
    if t % 10 == 9 or term:
        row = []
        for j, i in idx.items():
            ai = e.pol_act[i]; q = d.qpos[e.pol_qadr[i]]; c = d.ctrl[ai]
            row.append(f"{j[:5]} q {np.degrees(e.sign[i]*q):+5.1f} cmd {np.degrees(e.sign[i]*c):+5.1f} tq {abs(d.actuator_force[ai])/m.actuator_forcerange[ai,1]:4.0%} act {act_v[i]:+5.2f}")
        R = d.xmat[1].reshape(3, 3)
        print(f" t={(t+1)*0.02:4.2f} pelvis {d.qpos[2]:.3f} pitch {np.degrees(np.arctan2(-R[2,0],R[2,2])):+5.1f} | " + " | ".join(row))
    if term: print(" FELL"); break
