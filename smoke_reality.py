"""10-second check before a long run: imperfect data + Apollo ladder work, and flaws never pile up between episodes."""
import numpy as np
import torch

from policy import load_policy
from stand_env import AsimovStandEnv
from train import RANDOMIZE

torch.set_num_threads(1)
act, _, cfg = load_policy("runs/ppo_bigpool_v1_backup")
e = AsimovStandEnv(task="recover9", action_limit=cfg["action_limit"], robot="asimov", randomize=None,
                   history=cfg["history"], history_stride=cfg["history_stride"], feel=True, priv=False, joint_limits=None)
e.set_body_pool("bodies/pool_f3", ["asimov"], 2)
e.body_pool = {"asimov_05": e.body_pool["asimov_05"]}
e.set_beta({"asimov": 1.0})
e.set_reality(1.0)
for i in range(20):
    e.reset(seed=i)
e.set_reality(0.0)
e.reset(seed=99)
assert np.allclose(e.model.actuator_gainprm, e._nominal["gain"]) and np.allclose(e.model.body_mass, e._nominal["mass"])
print("ok: flaws reset to the exact body", flush=True)

e = AsimovStandEnv(task="recover9", action_limit=cfg["action_limit"], robot="asimov", randomize=RANDOMIZE,
                   history=cfg["history"], history_stride=cfg["history_stride"], feel=True, priv=False, joint_limits=None)
e.set_body_pool("bodies/pool_f3", ["asimov", "apollo"], 2)
e.set_beta({"asimov": 1.0, "apollo": 0.0})
e.set_episode_seconds(6)
e.set_push(0.02, 0.6)
e.set_bad_start(0.3, 0.4, True)
e.set_mid_change(0.01)
e.set_reality(1.0)
e.set_ladder({"apollo": 0.0})
for i in range(6):
    obs, _ = e.reset(seed=100 + i)
    done, n = False, 0
    while not done:
        obs, r, term, trunc, _ = e.step(act(obs))
        n += 1
        done = term or trunc
    b = e.body_var["base"]
    assert b != "apollo" or (len(e.push_log) == 0 and e._rl is None), "apollo at ladder 0 must be easy"
    print(f"ok: {b:7s} {n * 0.02:4.1f} s, pushes {len(e.push_log)}, delay {e._delay}, flaws {'on' if e._rl else 'off'}", flush=True)
print("smoke test passed", flush=True)
