"""Proof map (§5.68): does a policy stand across the whole body range? Tests an even grid of generated bodies from
bodies/pool_grid - 27 masses x 12 heights x payload 0 and 2 kg = 648 bodies - 1 start x 10 s each, no pushes.
Writes logs/grid_map_<run>.json and prints a text map (# stood 10 s, . fell).
    .venv/bin/python scripts/diag/grid_map.py runs/ppo_grid_v1_backup
"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np

MASSES = 3.15 + 0.25 * np.round(np.linspace(0, 311, 27))
HEIGHTS = 51.0 + 1.2 * np.round(np.linspace(0, 110, 12))
PAYLOADS = (0.0, 2.0)


def work(job):
    run, names = job
    sys.path.insert(0, ".")
    from policy import load_policy
    from stand_env import AsimovStandEnv
    act, _, cfg = load_policy(run)
    a = cfg["args"]
    e = AsimovStandEnv(task="recover9", robot="asimov", push_prob=0.0, init_noise=0.0, action_limit=cfg["action_limit"],
                       history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=cfg["priv"],
                       joint_limits=cfg["joint_limits"])
    e.set_body_pool("bodies/pool_grid", ["proc"], 4)
    e.set_beta({"proc": 1.0})
    if a.get("angle_language"):
        e.set_angle_language(True)
    if a.get("cmd_scale"):
        e.set_cmd_scale(True)
    if a.get("foot_level"):
        e.set_foot_level(a["foot_level"], float(str(a.get("foot_cap") or "0.5").split(":")[-1]), bool(a.get("foot_level_roll")))
    out = []
    for name in names:
        e.force_body = name
        obs = e.reset(seed=0)[0]
        for t in range(500):
            obs, _, term, _, _ = e.step(act(obs))
            if term:
                break
        out.append((name, (t + 1) * 0.02))
    return out


if __name__ == "__main__":
    run = sys.argv[1]
    names = [f"g_m{m:05.2f}_h{h:05.1f}_p{p:.1f}" for p in PAYLOADS for h in HEIGHTS for m in MASSES]
    names = [n for n in names if os.path.exists(f"bodies/pool_grid/{n}.json")]
    chunks = [names[i::8] for i in range(8)]
    res = {}
    with mp.get_context("spawn").Pool(8) as pool:
        for part in pool.imap_unordered(work, [(run, c) for c in chunks]):
            res.update(dict(part))
            print(f"  {len(res)}/{len(names)} bodies tested", flush=True)
    tag = run.rstrip("/").split("/")[-1]
    json.dump(dict(run=run, masses=MASSES.tolist(), heights=HEIGHTS.tolist(), payloads=PAYLOADS, seconds=res),
              open(f"logs/grid_map_{tag}.json", "w"))
    for p in PAYLOADS:
        ok = [res[f"g_m{m:05.2f}_h{h:05.1f}_p{p:.1f}"] >= 10 for h in HEIGHTS for m in MASSES]
        print(f"\npayload {p:.0f} kg: stood {sum(ok)}/{len(ok)} ({100 * np.mean(ok):.0f}%)   rows = height, columns = mass "
              f"{MASSES[0]:.0f} -> {MASSES[-1]:.0f} kg")
        for h in HEIGHTS[::-1]:
            print(f"  {h:5.0f} cm  " + "".join("#" if res[f"g_m{m:05.2f}_h{h:05.1f}_p{p:.1f}"] >= 10 else "." for m in MASSES))
