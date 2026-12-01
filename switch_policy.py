"""Mode switch: one policy recovers from shoves, another holds a proper quiet stance.

Both are RMA students with the same inputs (13 x 2-step feel history), so we run both every step and
pick / blend their actions:
  * RECOVER (e.g. student_v3, best push recovery) whenever the body is moving or tipping:
      |pelvis speed| > lin_thresh  or  |roll/pitch rate| > ang_thresh  or  tilt > tilt_thresh
  * after calm_s seconds without that, blend to STAND (e.g. student_v9, best quiet stance) over blend_s.
Thresholds come from measured sensor ranges (quiet: <= 0.04 m/s, <= 0.09 rad/s, <= 1.5 deg; just after
a push: ~0.4 m/s). The robot is still never told its body; each student infers it from feel.
Run folder = config.json with {"type": "switch", "recover": ..., "stand": ..., thresholds...}.
"""
import json
from pathlib import Path

import numpy as np

DT = 0.02


def load_switch_policy(run):
    from policy import load_policy
    cfg = json.loads((Path(run) / "config.json").read_text())
    rec_act, _, _ = load_policy(cfg["recover"])
    stand_act, _, _ = load_policy(cfg["stand"])
    lin_t, ang_t, tilt_t = cfg.get("lin_thresh", 0.12), cfg.get("ang_thresh", 0.4), cfg.get("tilt_thresh", 4.0)
    calm_steps = int(cfg.get("calm_s", 1.0) / DT)
    blend_steps = max(1, int(cfg.get("blend_s", 0.5) / DT))
    # debounce: the motion must exceed a threshold for this many steps in a row before RECOVER takes over
    # (1 = switch on a single-step spike, the original behaviour)
    trigger_steps = int(cfg.get("trigger_steps", 1))
    debounce_lin_off = bool(cfg.get("instant_lin", False))   # True: debounce only rotation/tilt spikes
    state = {"calm": calm_steps + blend_steps, "over": 0}   # start fully in STAND mode
    act_stats = {"stand_share": []}

    def act(obs):
        lin = np.linalg.norm(obs[6:8])                  # pelvis speed (body frame)
        ang = np.linalg.norm(obs[3:5]) / 0.25           # roll/pitch rate (obs scaled x0.25)
        tilt = np.degrees(np.arccos(np.clip(-obs[2], -1, 1)))
        state["over"] = state["over"] + 1 if (lin > lin_t or ang > ang_t or tilt > tilt_t) else 0
        instant = debounce_lin_off and lin > lin_t       # a shove shows up as body speed at once: no delay
        if instant or state["over"] >= trigger_steps or (state["over"] > 0 and state["calm"] < calm_steps):
            state["calm"] = 0                           # (already recovering: any spike keeps it there)
        else:
            state["calm"] += 1
        w = np.clip((state["calm"] - calm_steps) / blend_steps, 0.0, 1.0)   # 0 = RECOVER, 1 = STAND
        act_stats["stand_share"].append(w)
        a_rec = rec_act(obs)
        if w <= 0:
            return a_rec
        a_stand = stand_act(obs)
        return a_stand if w >= 1 else (1 - w) * a_rec + w * a_stand

    act.stats = act_stats
    return act, "switch", cfg
