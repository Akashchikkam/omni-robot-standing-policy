"""§5.96 Why does the harness not fade in training, when the same robot passes the test with the harness? Rebuilds real training episodes
(20 s, noise, changed bodies, bad starts, stop / go) at the harness level where the run ended, then removes one difference at a time.
    .venv/bin/python -u scripts/diag/train_vs_test.py runs/ppo_step_v8 g1fast"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
os.environ.setdefault("OMNI_TRAIN_ON", "h1_2,h2,adam_lite")          # as in scripts/train_step_v8.sh
torch.set_num_threads(1)
from policy import load_policy
from train import make_env

run, robot = sys.argv[1], sys.argv[2]
act, _, cfg = load_policy(run)
a = cfg["args"]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 10
last = [l for l in open(f"logs/{Path(run).name}.log") if "per robot" in l][-1]
H, beta = (float(re.search(rf" {robot} +[0-9.]+\|([0-9.]+)\|[0-9]+%\|harness ([0-9.]+)", last).group(i)) for i in (2, 1))
pool = Path(tempfile.mkdtemp())                                   # only this robot's bodies (the pool has 178,932)
for f in Path(a["pool"]).glob(f"{robot}_[0-9]*"):
    os.symlink(f.resolve(), pool / f.name)


def build(bad=True, body=True):
    e = make_env(0, 0, a["task"], cfg["action_limit"], "asimov", True, cfg["history"], cfg["history_stride"], True, False, None)()
    e = e.unwrapped
    e.set_body_pool(str(pool), [robot], 8)
    e.set_beta({robot: beta}); e.set_episode_seconds(a["episode_s"]); e.set_mid_change(a["mid_change"] if body else 0.0)
    e.set_push_by_height(True); e.set_push(a["push_prob"], a["push_speed"]); e.set_quiet_frac(a["quiet_frac"])
    e.set_walk(True, a["walk_stand_p"], 5.0, a["walk_clock"], a["step_only"])
    e.set_step_motion(a["step_motion"], a["weight_first"], a["own_shift"], a["shift_roll"], a["land_wide"])
    e.set_step_pay(a["wait_free"], a["fall_pen_step"])
    e.set_bad_start(a["bad_start"] if bad else 0.0, 0.4, True)
    e.set_angle_language(True)
    if a.get("body_setup"):
        e.set_body_setup(True)
    e.set_exact_share(a["exact_share"] if body else 1.0)
    if not body:
        e.randomize = {}
    e.set_push_calm({robot: (99.0, 5.0)}); e.set_ladder({robot: 1.0}); e.set_reality({robot: 0.0})
    e.set_stance(json.loads(a["stance"]))
    e.set_foot_level(a["foot_level"], 0.5, bool(a["foot_level_roll"]))
    e.set_harness({robot: H})
    return e


def go(name, noise=0.2, bad=True, body=True, walk="mix"):
    e, rng = build(bad, body), np.random.default_rng(0)
    if walk == "step":
        e.walk["stand_p"] = 0.0
    up, share, falls, nbad, fbad = [], [], dict(stepping=0, let_go=0, standing=0, stopped=0), 0, 0
    early, since = 0, []
    for ep in range(N):
        obs, t, term, last_h = e.reset(seed=ep)[0], 0, False, None
        nbad += e.started_bad
        while t < e.max_steps and not term:
            mode = "stepping" if e._moving() else "let_go" if e.h_now > 0 else "standing" if last_h is None else "stopped"
            if e.h_now > 0:
                last_h = t
            obs, _, term, _, _ = e.step(np.array(act(obs)) + noise * rng.normal(size=13).astype(np.float32)); t += 1
        up.append(t * 0.02)
        if term:
            if mode == "stopped":
                since.append((t - last_h) * 0.02)
            falls[mode] += 1; fbad += e.started_bad; early += t < 100
        if e._steps_asked >= 2:
            share.append(e._steps_made / e._steps_asked)
    print(f"{robot:9s} {name:30s} H {H:.2f} | survives {np.mean(up):4.1f} of 20 s ({100 * np.mean(up) / 20:3.0f} %, needs 80) | steps "
          f"{100 * np.mean(share) if share else 0:3.0f} % (needs 60) | falls {sum(falls.values()):2d}/{N}: stepping {falls['stepping']}, letting go "
          f"{falls['let_go']}, standing from the start {falls['standing']}, standing after a stop {falls['stopped']} (s after the harness let go: {' '.join(f'{x:.1f}' for x in since)}) | in first 2 s {early} | bad starts {nbad}, fell {fbad}", flush=True)


if len(sys.argv) > 4:                                            # short version
    go("as in training"); sys.exit()
go("as in training")
go("- no noise", noise=0.0)
go("- normal starts", bad=False)
go("- exact body", body=False)
go("- always stepping", walk="step")
go("- none of these", noise=0.0, bad=False, body=False, walk="step")
