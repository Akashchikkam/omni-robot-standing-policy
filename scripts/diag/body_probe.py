"""How well does a policy recognise the body it is in? (probe test)

Runs the policy for its first 0.5 s (25 control steps, standing, no shoves) on many bodies and reads its "body memory":
the 128 numbers its history encoder makes from the last 0.5 s of sensing. A simple linear read-out (ridge regression)
is fitted on 80 % of the bodies and tested on the other 20 % (bodies it was never fitted on) and on the 11 real robots.
If the read-out can predict a body's mass, height and motor strength from those numbers, the policy carries that
information internally, i.e. it has recognised the body type. R2 = 1 perfect, 0 = no better than guessing the average.
    .venv/bin/python scripts/diag/body_probe.py runs/ppo_mix_v1_backup
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
import scene
from one_student import OnePolicy
from stand_env import AsimovStandEnv

RUN = sys.argv[1] if len(sys.argv) > 1 else "runs/ppo_mix_v1_backup"
N_EP = 500
REAL = ("asimov", "g1fast", "h1", "n1", "apollo", "r1", "t1", "op3", "adam_lite", "h1_2", "h2")
TARGETS = ("mass kg", "height m", "hip stiff", "knee stiff", "ankle stiff", "ankle force", "ankle-roll force")

cfg = json.load(open(f"{RUN}/config.json"))
a = cfg["args"]
net = OnePolicy(history=cfg["history"])
net.load_state_dict(torch.load(f"{RUN}/policy.pt", map_location="cpu"))
net.eval()
nz = np.load(f"{RUN}/hist_norm.npz")
mean, std = torch.tensor(nz["mean"]), torch.tensor(nz["std"])
lim = float(cfg["action_limit"])
J = {j: scene.POLICY_JOINTS.index(f"left_{j}_joint") for j in ("hip_pitch", "knee", "ankle_pitch", "ankle_roll")}


def run_net(obs):
    x = torch.clamp((torch.as_tensor(obs, dtype=torch.float32)[None] - mean) / std, -10, 10)
    h = x.reshape(1, net.history, net.frame_dim)
    with torch.no_grad():
        z = net.enc(net.conv(h.transpose(1, 2)))
        act = net.mlp(torch.cat([z, h[:, 0]], dim=1))
    return z[0].numpy(), np.clip(act[0].numpy(), -lim, lim)


def truth(e):
    m = e.model
    M = float(m.body_mass[1:].sum())
    MgL = M * 9.81 * e.pelvis_z0
    kp = lambda j: m.actuator_gainprm[e.pol_act[J[j]], 0] / MgL
    tau = lambda j: m.actuator_forcerange[e.pol_act[J[j]], 1] / MgL
    return [M, e.pelvis_z0, kp("hip_pitch"), kp("knee"), kp("ankle_pitch"), tau("ankle_pitch"),
            tau("ankle_roll") if e.valid[J["ankle_roll"]] else np.nan]


def setup(e, robot=None):
    if robot is not None:
        e.set_stance({robot: e.ideal_stance()})
    elif a.get("stance"):
        e.set_stance(json.loads(a["stance"]))
    if a.get("angle_language"):
        e.set_angle_language(True)
    if a.get("cmd_scale"):
        e.set_cmd_scale(True)
    if a.get("foot_level"):
        e.set_foot_level(a["foot_level"], float(str(a.get("foot_cap") or "0.5").split(":")[-1]), bool(a.get("foot_level_roll")))


def episode(e, seed):
    obs = e.reset(seed=seed)[0]
    for t in range(25):
        z, act = run_net(obs)
        obs, _, term, _, _ = e.step(act)
        if term:
            return None
    return run_net(obs)[0]


kw = dict(history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=cfg["priv"],
          joint_limits=cfg["joint_limits"])
e = AsimovStandEnv(task="recover9", robot="asimov", push_prob=0.0, action_limit=lim, **kw)
e.set_body_pool(a["pool"], a["bases"].split(","), 16)
setup(e)
X, Y, names = [], [], []
t0 = time.time()
for i in range(N_EP):
    z = episode(e, 1000 + i)
    if z is not None:
        X.append(z), Y.append(truth(e)), names.append(e.body_name)
    if i % 100 == 99:
        print(f"  {i + 1}/{N_EP} training-pool episodes ({time.time() - t0:.0f} s)", flush=True)
X, Y = np.array(X), np.array(Y)

bodies = sorted(set(names))
rng = np.random.default_rng(0)
test_b = set(rng.choice(bodies, size=len(bodies) // 5, replace=False))
te = np.array([n in test_b for n in names])
Xm, Xs = X[~te].mean(0), X[~te].std(0) + 1e-6
fit = lambda A: np.c_[(A - Xm) / Xs, np.ones(len(A))]
W = []
print(f"\n{len(X)} episodes on {len(bodies)} bodies; read-out fitted on {len(bodies) - len(test_b)} bodies, "
      f"tested on {len(test_b)} bodies it never saw\n")
print(f"{'body property':18s} R2 on unseen bodies   typical error")
for k, name in enumerate(TARGETS):
    y = np.log(Y[:, k])
    ok = np.isfinite(y)
    A, b = fit(X[~te & ok]), y[~te & ok]
    w = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ b)
    W.append(w)
    p, t = fit(X[te & ok]) @ w, y[te & ok]
    r2 = 1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2)
    err = np.median(np.abs(np.exp(p - t) - 1)) * 100
    print(f"{name:18s} {r2:6.2f}               {err:4.0f} %")

print(f"\nreal robots (plain models, 3 starts each): predicted / true")
print(f"{'robot':10s} " + "  ".join(f"{n:>17s}" for n in TARGETS[:5]))
for r in REAL:
    er = AsimovStandEnv(task="recover9", robot=r, push_prob=0.0, init_noise=0.0, action_limit=lim, **kw)
    setup(er, r)
    zs = [z for z in (episode(er, s) for s in range(3)) if z is not None]
    if not zs:
        print(f"{r:10s} fell before 0.5 s")
        continue
    y = truth(er)
    p = np.exp(fit(np.array(zs)) @ np.array(W).T).mean(0)
    print(f"{r:10s} " + "  ".join(f"{p[k]:7.3g} / {y[k]:7.3g}" for k in range(5)), flush=True)
