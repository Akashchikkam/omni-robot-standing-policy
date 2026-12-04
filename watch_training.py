"""Watch a training run: each time it saves a new policy, test that checkpoint standing still on every robot and
print how each one behaves. Observation only: nothing here goes back into training (the unseen robots are only
tested, never trained on).

    .venv/bin/python -u watch_training.py runs/ppo_omni_v4 2>&1 | tee logs/watch_ppo_omni_v4.log
"""
import argparse
import collections
import time
from pathlib import Path

import numpy as np
import torch

from exam_round3 import TRAINED, UNSEEN
from policy import load_policy
from stand_env import AsimovStandEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=20.0)
    args = ap.parse_args()
    torch.set_num_threads(1)
    run = Path(args.run)
    while not (run / "policy.pt").exists():
        time.sleep(5)
    _, _, cfg = load_policy(run)
    kw = dict(history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=False,
              joint_limits=None, action_limit=cfg["action_limit"], task="recover", push_prob=0.0)
    print("building robots ...", flush=True)
    envs = {}
    for r in UNSEEN + TRAINED:
        envs[r] = AsimovStandEnv(robot=r, **kw)
        envs[r].set_episode_seconds(args.seconds)
    last, n = 0.0, 0
    print(f"watching {run}/policy.pt — standing still, {args.episodes} x {args.seconds:.0f} s per robot, no shoves",
          flush=True)
    while True:
        mt = (run / "policy.pt").stat().st_mtime
        if mt == last:
            if (run / "DONE").exists():
                break
            time.sleep(10)
            continue
        time.sleep(2)                                   # let the save finish
        try:
            act, _, _ = load_policy(run)
        except Exception as e:                          # caught mid-write: try again next round
            print("  (checkpoint not readable yet:", e, ")", flush=True)
            time.sleep(5)
            continue
        last, n = mt, n + 1
        steps = ""
        log = run.parent.parent / "logs" / f"{run.name}.log"
        if log.exists():
            lines = [l for l in log.read_text().splitlines() if l.startswith("[upd")]
            steps = lines[-1].split("|")[1].strip() if lines else ""
        print(f"\n=== check {n}  ({time.strftime('%H:%M:%S')}, training at {steps}) ===", flush=True)
        for r, env in envs.items():
            res = []
            for ep in range(args.episodes):
                obs, _ = env.reset(seed=900 + ep)
                done, info = False, {}
                while not done:
                    obs, _, term, trunc, info = env.step(act(obs))
                    done = term or trunc
                res.append(info["behaviour"])
            stood = sum(x["fell"] is None for x in res)
            falls = collections.Counter(x["fell"] for x in res if x["fell"])
            print(f"  {'UNSEEN ' if r in UNSEEN else 'trained'} {r:9s} stood {stood}/{len(res)}  "
                  f"({np.mean([x['secs'] for x in res]):4.1f}s)  falls: {', '.join(f'{k} {v}' for k, v in falls.items()) or '-':14s}"
                  f" width {np.mean([x['width_cm'] for x in res]):+5.1f} cm  slide {np.mean([x['slide_cm'] for x in res]):5.1f} cm"
                  f"  drift {np.mean([x['drift_cm'] for x in res]):5.1f} cm  turn {np.mean([x['turn_deg'] for x in res]):3.0f} deg",
                  flush=True)
    print("training finished; watcher stopped", flush=True)


if __name__ == "__main__":
    main()
