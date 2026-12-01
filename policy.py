"""Load a trained run as a plain obs -> action function (no SB3 env wrappers needed)."""
import json
import pickle
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO


def load_policy(run_dir, checkpoint=None):
    run = Path(run_dir)
    cfg_file = run / "config.json"
    if cfg_file.exists() and json.loads(cfg_file.read_text()).get("type") == "switch":
        from switch_policy import load_switch_policy
        return load_switch_policy(run)
    if cfg_file.exists() and json.loads(cfg_file.read_text()).get("type") == "one_student":
        from one_student import load_one_policy
        return load_one_policy(run)
    if cfg_file.exists() and json.loads(cfg_file.read_text()).get("type") == "rma_student":
        from rma_student import load_student_policy
        return load_student_policy(run)
    model_path = Path(checkpoint) if checkpoint else run / "final_model.zip"
    if not model_path.exists():  # training still running: use the newest checkpoint
        ckpts = sorted((run / "checkpoints").glob("*.zip"), key=lambda p: p.stat().st_mtime)
        model_path = ckpts[-1]
    model = PPO.load(str(model_path), device="cpu")
    with open(run / "vecnormalize.pkl", "rb") as f:
        vn = pickle.load(f)
    mean, var, clip, eps = vn.obs_rms.mean, vn.obs_rms.var, vn.clip_obs, vn.epsilon

    def act(obs):
        o = np.clip((obs - mean) / np.sqrt(var + eps), -clip, clip)
        a, _ = model.predict(o.astype(np.float32), deterministic=True)
        return a

    cfg_path = run / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {"task": "stand", "action_limit": 1.0}
    return act, model_path.name, cfg
