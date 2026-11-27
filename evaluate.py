"""Compare trained policies (and PD-only) across push strengths.

    .venv/bin/python evaluate.py runs/stand_v1 runs/stand_v2
"""
import sys

import numpy as np

from policy import load_policy
from stand_env import AsimovStandEnv

EPISODES = 10
# (label, push_prob per 50 Hz step, max push speed m/s). v1 trained at (0.01, 0.6).
LEVELS = [
    ("no pushes", 0.0, 0.0),
    ("v1 training (0.6 m/s)", 0.01, 0.6),
    ("1.0 m/s", 0.015, 1.0),
    ("1.4 m/s", 0.015, 1.4),
    ("1.8 m/s (beyond v2)", 0.015, 1.8),
]


def run(env, act):
    lens, falls = [], 0
    for ep in range(EPISODES):
        obs, _ = env.reset(seed=1000 + ep)
        done, steps = False, 0
        while not done:
            obs, _, term, trunc, info = env.step(act(obs))
            steps += 1
            done = term or trunc
        lens.append(steps * 0.02)
        falls += info["fell"]
    return np.mean(lens), falls


if __name__ == "__main__":
    args = sys.argv[1:]
    robot, rand = "asimov", None
    if "--robot" in args:
        i = args.index("--robot"); robot = args[i + 1]; del args[i:i + 2]
    if "--vary" in args:  # e.g. --vary 0.25: random bodies, +/-25% mass, kp, torque; friction +/-50%
        i = args.index("--vary"); f = float(args[i + 1]); del args[i:i + 2]
        rand = {"mass": f, "kp": f, "torque": f, "friction": min(0.6, 2 * f)}
    runs = args or ["runs/stand_v1"]
    policies = [("PD only", lambda o: np.zeros(13), 1.0, {})]
    for r in runs:
        act, name, cfg = load_policy(r)
        obs_kw = dict(history=cfg.get("history", 1), history_stride=cfg.get("history_stride", 1),
                      feel=cfg.get("feel", False), priv=cfg.get("priv", False),
                      joint_limits=cfg.get("joint_limits"))
        policies.append((r.rstrip("/").split("/")[-1], act, cfg["action_limit"], obs_kw))

    print(f"Body: {robot}{' (varied +/-%d%%)' % (rand['mass'] * 100) if rand else ''}. Mean survival (s, max 20) and falls out of {EPISODES}\n")
    print(f"{'push level':<24}" + "".join(f"{n:>18}" for n, *_ in policies))
    for label, prob, speed in LEVELS:
        cells = []
        for _, act, limit, obs_kw in policies:
            env = AsimovStandEnv(push_prob=prob, push_speed=speed, action_limit=limit, robot=robot,
                                 randomize=rand, **obs_kw)
            mean_len, falls = run(env, act)
            cells.append(f"{mean_len:5.1f}s {falls:>2}/{EPISODES} fell")
        print(f"{label:<24}" + "".join(f"{c:>18}" for c in cells), flush=True)
