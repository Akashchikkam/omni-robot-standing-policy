"""How well does a student's self-sense recognise its body?

    .venv/bin/python selfsense_probe.py runs/student_v3_backup runs/selfsense_v1_backup

Runs each student on all 3 robots with hidden body randomization (25 episodes each, pushes up to 1.0 m/s)
and reports, after it has had 0.5 s to "feel" its body:
  * body-code error vs the teacher's code (lower = better), over time since the episode started;
  * which-robot accuracy (nearest-centroid on its code);
  * per robot, how much of each hidden property its code reveals (R² of a linear readout; 1 = fully):
    mass scale, friction, motor stiffness (kp), motor strength (torque limit).
"""
import json
import sys

import numpy as np
import torch

from rma_student import Student, Teacher
from stand_env import AsimovStandEnv

R = {"mass": .15, "friction": .4, "kp": .15, "torque": .15}
FACTS = {4: "mass", 5: "friction", 6: "stiffness", 7: "strength"}
ROBOTS = ["asimov", "g1", "h1"]


def r2(X, y):
    X1 = np.c_[X, np.ones(len(X))]
    w = np.linalg.lstsq(X1, y, rcond=None)[0]
    return 1 - (y - X1 @ w).var() / max(y.var(), 1e-9)


def probe(run, episodes=25):
    cfg = json.load(open(f"{run}/config.json"))
    T = Teacher(cfg["teacher"])
    S = Student(history=cfg.get("history", 13), aux_dim=8 if cfg.get("aux_weight", 0) else 0)
    S.load_state_dict(torch.load(f"{run}/student.pt", map_location="cpu")); S.eval()
    nz = np.load(f"{run}/hist_norm.npz"); hm, hs = torch.tensor(nz["mean"]), torch.tensor(nz["std"])
    Z, ZT, P, B, TT = [], [], [], [], []
    for bi, robot in enumerate(ROBOTS):
        e = AsimovStandEnv(robot=robot, history=cfg.get("history", 13), history_stride=cfg.get("history_stride", 2),
                           feel=True, action_limit=cfg["action_limit"], joint_limits=cfg.get("joint_limits"),
                           randomize=R, push_prob=0.01, push_speed=1.0)
        for ep in range(episodes):
            o, info = e.reset(seed=300 + ep); done, t = False, 0
            while not done and t < 250:
                with torch.no_grad():
                    x = torch.tensor(o, dtype=torch.float32)[None]
                    zh = S(torch.clamp((x - hm) / hs, -10, 10))
                    zt = T.body_code(torch.tensor(info["priv"], dtype=torch.float32)[None])
                    a = T.act(x[:, :T.base], zh)[0].numpy()
                Z.append(zh[0].numpy()); ZT.append(zt[0].numpy()); P.append(info["priv"]); B.append(bi); TT.append(t)
                o, _, te, tr, info = e.step(a); done = te or tr; t += 1
    Z, ZT, P, B, TT = map(np.array, (Z, ZT, P, B, TT))
    err = np.linalg.norm(Z - ZT, axis=1) / np.linalg.norm(ZT, axis=1).mean()
    m = TT >= 25
    C = np.array([Z[m & (B == b)].mean(0) for b in range(3)])
    acc = (np.argmin(((Z[m][:, None, :] - C[None]) ** 2).sum(-1), 1) == B[m]).mean()
    res = dict(err_first=err[TT == 0].mean(), err_quarter=err[(TT >= 1) & (TT < 13)].mean(),
               err_settled=err[m].mean(), acc=acc,
               r2={FACTS[k]: [r2(Z[m & (B == b)], P[m & (B == b), k]) for b in range(3)] for k in FACTS})
    return res


def main():
    runs = sys.argv[1:]
    res = {r: probe(r) for r in runs}
    names = [r.rstrip("/").split("/")[-1] for r in runs]
    print(f"{'':34}" + "".join(f"{n:>24}" for n in names))
    print(f"{'body-code error, first step':34}" + "".join(f"{res[r]['err_first']*100:>23.0f}%" for r in runs))
    print(f"{'body-code error, 0.02-0.25 s':34}" + "".join(f"{res[r]['err_quarter']*100:>23.0f}%" for r in runs))
    print(f"{'body-code error, after 0.5 s':34}" + "".join(f"{res[r]['err_settled']*100:>23.0f}%" for r in runs))
    print(f"{'which robot? (after 0.5 s)':34}" + "".join(f"{res[r]['acc']*100:>23.1f}%" for r in runs))
    print("\nhow much of each hidden property the self-sense reveals (R², asimov / g1 / h1; 1 = fully):")
    for f in FACTS.values():
        print(f"  {f:<32}" + "".join(f"{' / '.join(f'{v:.2f}' for v in res[r]['r2'][f]):>24}" for r in runs))


if __name__ == "__main__":
    main()
