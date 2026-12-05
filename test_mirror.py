"""Check mirror.py on the real training robots: run an action sequence A and its mirror image mirror(A) from the
same (symmetric) stand pose; the second run's observations should be the mirror of the first run's.
Also checks the CoM / capture-point reward is ~1 standing still.

    .venv/bin/python -u test_mirror.py
"""
import mujoco
import numpy as np

from mirror import mirror_act_np, mirror_obs_np
from rma_student import HISTORY, STRIDE
from stand_env import AsimovStandEnv
from ppo_direct import TRAIN_BASES


def run(env, acts):
    env.reset(seed=0)
    d = env.data
    mujoco.mj_resetDataKeyframe(env.model, d, env.key.id)
    d.ctrl[:] = env.ctrl_default
    mujoco.mj_forward(env.model, d)
    env.last_action[:] = 0
    obs = [env._obs(reset=True)]
    for a in acts:
        o, r, term, trunc, _ = env.step(a)
        obs.append(o)
        if term:
            break
    return np.array(obs)


rng = np.random.default_rng(0)
print(f"{'robot':10s} {'steps':>5s} {'mirror err':>10s} {'no-mirror diff':>14s} {'involution':>10s} {'CoM rew':>8s}")
for base in TRAIN_BASES:
    env = AsimovStandEnv(task="recover7", action_limit=2.0, robot=base, randomize=None,
                         history=HISTORY, history_stride=STRIDE, feel=True, priv=False)
    env.init_noise = 0.0
    env.set_push(0.0, 0.0)
    env.set_com_weight(1.0)
    n = 25
    acts = np.cumsum(rng.normal(0, 0.08, (n, 13)), 0).clip(-0.4, 0.4).astype(np.float32)
    oa = run(env, acts)
    com_rew = env._capture_reward()
    ob = run(env, mirror_act_np(acts))
    k = min(len(oa), len(ob))
    scale = np.abs(oa[:k]).max() + 1e-9
    err = np.abs(mirror_obs_np(oa[:k]) - ob[:k]).max() / scale
    diff = np.abs(oa[:k] - ob[:k]).max() / scale
    inv = np.abs(mirror_obs_np(mirror_obs_np(oa)) - oa).max()
    run(env, np.zeros((5, 13), np.float32))
    still = env._capture_reward()
    print(f"{base:10s} {k:5d} {err:10.4f} {diff:14.4f} {inv:10.1e} {still:8.3f}  (after moving {com_rew:.3f})", flush=True)
print("mirror err should be ~0 (much smaller than no-mirror diff); involution 0; CoM reward ~1 when still")
