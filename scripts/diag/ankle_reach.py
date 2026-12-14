"""Same policy (ppo_mix_v1); the ankle-pitch command range is multiplied by k (k=1 = as trained). 3 starts x 10 s."""
import sys, os, numpy as np
sys.path.insert(0, os.getcwd())
import scene
from policy import load_policy
from stand_env import AsimovStandEnv
robot = sys.argv[1]
act, _, cfg = load_policy("runs/ppo_mix_v1_backup")
kw = dict(history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=cfg["priv"], joint_limits=cfg["joint_limits"])
ai = [scene.POLICY_JOINTS.index(f"{s}_ankle_pitch_joint") for s in ("left", "right")]
row = []
for k in (1.0, 2.0, 3.0):
    e = AsimovStandEnv(task="recover9", push_prob=0.0, init_noise=0.0, action_limit=cfg["action_limit"], robot=robot, **kw)
    e.set_stance({robot: e.ideal_stance()}); e.set_angle_language(True); e.set_foot_level(0.1, 0.5, True)
    e.limit_vec[ai] *= k; e.action_limit = float(e.limit_vec.max())
    secs = []
    for seed in range(3):
        obs = e.reset(seed=seed)[0]
        for t in range(500):
            a = act(obs).copy(); a[ai] *= k
            obs, _, term, _, _ = e.step(a)
            if term: break
        secs.append((t + 1) * 0.02)
    row.append(f"ankle range x{k:.0f}: stood {sum(s >= 10 for s in secs)}/3 ({np.mean(secs):4.1f} s)")
print(f"{robot:9s} " + " | ".join(row), flush=True)
