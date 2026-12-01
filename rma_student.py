"""RMA phase 2: train a student that recognises its body from "feel" history alone.

The teacher (train.py --priv) sees privileged body info and turns it into an 8-number body code z.
The student sees only what a real robot could sense — the last 0.5 s of base observations plus
motor effort and tracking error (stand_env feel=True, history 13 x stride 2) — and learns to
predict that same z. At run time: z_hat = student(history); action = teacher_controller(obs, z_hat).
Privileged info is used only as a training label, never as an input.

Training is DAgger-style: the student drives the robot (so it learns from its own mistakes),
with the teacher's z used for a decaying fraction of steps early on.

    .venv/bin/python -u rma_student.py --teacher runs/teacher_v1 --name student_v1 --steps 3000000
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv

from feel_net import HistoryEncoder  # noqa: F401  (teacher/feel models reference feel_net)
from train import RANDOMIZE, make_env

HISTORY, STRIDE = 13, 2


class Student(nn.Module):
    """Self-sense: feel history (history frames x 75) -> body code z_hat (8).
    aux_dim > 0 adds a second head that estimates the privileged body facts directly
    (height, mass, ankle roll, foot width, mass/friction/kp/torque scales)."""
    def __init__(self, frame_dim=75, history=HISTORY, z_dim=8, aux_dim=0):
        super().__init__()
        self.frame_dim, self.history = frame_dim, history
        self.conv = nn.Sequential(
            nn.Conv1d(frame_dim, 32, kernel_size=1), nn.ELU(),
            nn.Conv1d(32, 32, kernel_size=3, stride=2, padding=1), nn.ELU(),
            nn.Conv1d(32, 32, kernel_size=3, stride=2, padding=1), nn.ELU(),
        )
        with torch.no_grad():
            n = self.conv(torch.zeros(1, frame_dim, history)).numel()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(n, 64), nn.ELU(), nn.Linear(64, z_dim))
        self.aux = nn.Linear(64, aux_dim) if aux_dim else None

    def forward_both(self, hist):  # hist: [B, history*frame], newest frame first, normalized
        x = hist.reshape(hist.shape[0], self.history, self.frame_dim).transpose(1, 2)
        h = self.head[:3](self.conv(x))
        return self.head[3](h), (self.aux(h) if self.aux is not None else None)

    def forward(self, hist):
        return self.forward_both(hist)[0]


class Teacher:
    """Frozen teacher pieces: obs normalization, body-code encoder, balance controller."""
    def __init__(self, run):
        run = Path(run)
        path = run / "final_model.zip"
        if not path.exists():  # teacher still training: newest checkpoint (for smoke tests)
            path = sorted((run / "checkpoints").glob("*.zip"), key=lambda q: q.stat().st_mtime)[-1]
        self.model = PPO.load(str(path), device="cpu")
        vn = pickle.load(open(run / "vecnormalize.pkl", "rb"))
        fe = self.model.policy.features_extractor
        self.base = fe.base_dim
        self.mean = torch.tensor(vn.obs_rms.mean, dtype=torch.float32)
        self.std = torch.tensor(np.sqrt(vn.obs_rms.var + vn.epsilon), dtype=torch.float32)
        self.clip = vn.clip_obs
        for p in self.model.policy.parameters():
            p.requires_grad_(False)
        tcfg = json.loads((run / "config.json").read_text())
        from stand_env import limit_vector
        self.limit = float(tcfg.get("action_limit", 1.0))
        self.joint_limits = tcfg.get("joint_limits")
        self.limit_vec = torch.tensor(limit_vector(self.limit, self.joint_limits))

    def norm(self, x, lo, hi):
        return torch.clamp((x - self.mean[lo:hi]) / self.std[lo:hi], -self.clip, self.clip)

    def body_code(self, priv):
        return self.model.policy.features_extractor.enc(self.norm(priv, self.base, None))

    def act(self, base_obs, z):
        feats = torch.cat([self.norm(base_obs, 0, self.base), z], dim=1)
        latent = self.model.policy.mlp_extractor.forward_actor(feats)
        return torch.clamp(self.model.policy.action_net(latent), -self.limit_vec, self.limit_vec)


def load_student_policy(run):
    """obs (feel history, 975) -> action, for evaluate.py / play.py."""
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    teacher = Teacher(cfg["teacher"])
    student = Student(history=cfg.get("history", HISTORY), aux_dim=8 if cfg.get("aux_weight", 0) else 0)
    student.load_state_dict(torch.load(run / "student.pt", map_location="cpu"))
    student.eval()
    norm = np.load(run / "hist_norm.npz")
    mean, std = torch.tensor(norm["mean"]), torch.tensor(norm["std"])
    frame = student.frame_dim

    def act(obs):
        with torch.no_grad():
            o = torch.tensor(obs, dtype=torch.float32)[None]
            z = student(torch.clamp((o - mean) / std, -10, 10))
            return teacher.act(o[:, :teacher.base], z)[0].numpy()

    return act, "student.pt", cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--hist-norm-from", default="runs/feel_v1_backup",
                    help="run whose VecNormalize stats (same 975-d feel history) normalize the student input")
    ap.add_argument("--name", default="student_v1")
    ap.add_argument("--robot", default="asimov,g1,h1")
    ap.add_argument("--envs", type=int, default=6)
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--push-start", type=float, default=0.6)
    ap.add_argument("--push-end", type=float, default=1.2)
    ap.add_argument("--push-prob", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--history", type=int, default=HISTORY, help="frames of feel history (25 x stride 2 = 1 s)")
    ap.add_argument("--stride", type=int, default=STRIDE)
    ap.add_argument("--beta-frac", type=float, default=0.2,
                    help="teacher-code share decays 1 -> 0 over this fraction of training (DAgger)")
    ap.add_argument("--quiet-frac", type=float, default=0.0, help="share of push-free episodes")
    ap.add_argument("--bad-start", type=float, default=0.0, help="share of episodes starting twisted/wide")
    ap.add_argument("--bad-wide-max", type=float, default=None, help="max extra hip roll for bad starts (rad)")
    ap.add_argument("--variants", type=int, default=0, help="train on N varied copies of each robot (new body each episode)")
    ap.add_argument("--bad-flat", action="store_true", help="bad starts: wide feet planted flat (ankle roll compensates)")
    ap.add_argument("--aux-weight", type=float, default=0.0,
                    help="self-sense: also estimate the 8 body facts directly (loss weight)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    teacher = Teacher(args.teacher)
    json.dump({"type": "rma_student", "teacher": args.teacher, "task": "recover", "action_limit": teacher.limit,
               "robot": args.robot, "randomize": RANDOMIZE, "history": args.history, "history_stride": args.stride,
               "aux_weight": args.aux_weight,
               "feel": True, "priv": False, "joint_limits": teacher.joint_limits}, open(out / "config.json", "w"))

    vn = pickle.load(open(Path(args.hist_norm_from) / "vecnormalize.pkl", "rb"))
    frame = 75                                   # per-frame stats are the same in every history slot
    h_mean = torch.tensor(np.tile(vn.obs_rms.mean[:frame], args.history), dtype=torch.float32)
    h_std = torch.tensor(np.tile(np.sqrt(vn.obs_rms.var[:frame] + vn.epsilon), args.history), dtype=torch.float32)
    np.savez(out / "hist_norm.npz", mean=h_mean.numpy(), std=h_std.numpy())

    bodies = (args.robot.split(",") * args.envs)[:args.envs]
    print("bodies per env:", bodies, flush=True)
    venv = SubprocVecEnv([make_env(i, args.seed, "recover", teacher.limit, bodies[i], True, args.history, args.stride, True, False,
                                   teacher.joint_limits)
                          for i in range(args.envs)])
    if args.variants:
        for i in range(venv.num_envs):
            venv.env_method("set_variants", args.variants, args.seed * 1000 + i, indices=[i])
    venv.env_method("set_push", args.push_prob, args.push_start)
    if args.quiet_frac:
        venv.env_method("set_quiet_frac", args.quiet_frac)
    if args.bad_start:
        venv.env_method("set_bad_start", args.bad_start, args.bad_wide_max, args.bad_flat)

    student = Student(history=args.history, aux_dim=8 if args.aux_weight else 0)
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    buf_h, buf_b, buf_p = [], [], []          # history obs, base obs, privileged info
    BUF = 200_000
    obs = venv.reset()
    priv = np.array(venv.env_method("_privileged"))
    steps, ep_lens, cur_len = 0, [], np.zeros(args.envs)
    t0, last_print, losses = time.time(), 0, []
    while steps < args.steps:
        frac = steps / args.steps
        beta = max(0.0, 1.0 - frac / args.beta_frac)   # teacher-z share: 1 -> 0 over the first beta_frac
        speed = args.push_start + min(1.0, frac / 0.7) * (args.push_end - args.push_start)
        if steps % 30_000 < args.envs:
            venv.env_method("set_push", args.push_prob, round(speed, 2))
        with torch.no_grad():
            o = torch.tensor(obs, dtype=torch.float32)
            z_hat = student(torch.clamp((o - h_mean) / h_std, -10, 10))
            z_true = teacher.body_code(torch.tensor(priv, dtype=torch.float32))
            use_true = torch.rand(args.envs, 1) < beta
            act = teacher.act(o[:, :teacher.base], torch.where(use_true, z_true, z_hat)).numpy()
        buf_h.append(obs.copy()); buf_b.append(obs[:, :teacher.base].copy()); buf_p.append(priv.copy())
        obs, _, dones, infos = venv.step(act)
        priv = np.array([inf["priv"] for inf in infos])
        cur_len += 1
        for i, d in enumerate(dones):
            if d:  # auto-reset: info holds the finished episode's body; fetch the new one
                priv[i] = venv.env_method("_privileged", indices=[i])[0]
                ep_lens.append(cur_len[i] * 0.02)
                cur_len[i] = 0
        steps += args.envs

        if len(buf_h) * args.envs >= 3072:     # train after each ~3k new samples
            H = torch.tensor(np.concatenate(buf_h), dtype=torch.float32)
            B = torch.tensor(np.concatenate(buf_b), dtype=torch.float32)
            P = torch.tensor(np.concatenate(buf_p), dtype=torch.float32)
            if not hasattr(main, "data"):
                main.data = (H, B, P)
            else:
                main.data = tuple(torch.cat([a, b])[-BUF:] for a, b in zip(main.data, (H, B, P)))
            buf_h, buf_b, buf_p = [], [], []
            DH, DB, DP = main.data
            for _ in range(8):
                idx = torch.randint(0, DH.shape[0], (512,))
                hn = torch.clamp((DH[idx] - h_mean) / h_std, -10, 10)
                zt = teacher.body_code(DP[idx])
                zh, facts = student.forward_both(hn)
                loss = ((zh - zt) ** 2).mean() + ((teacher.act(DB[idx], zh) - teacher.act(DB[idx], zt)) ** 2).mean()
                if facts is not None:   # self-sense: estimate the body facts themselves (teacher-normalized)
                    loss = loss + args.aux_weight * ((facts - teacher.norm(DP[idx], teacher.base, None)) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())

        if steps - last_print >= 50_000:
            last_print = steps
            lens = np.mean(ep_lens[-60:]) if ep_lens else float("nan")
            print(f"[{steps:>9,} steps | {steps / (time.time() - t0):,.0f}/s] mean episode {lens:5.1f}s / 20s, "
                  f"imitation loss {np.mean(losses[-100:]) if losses else float('nan'):.4f}, "
                  f"teacher-z share {beta:.2f}, push {speed:.2f} m/s", flush=True)
            torch.save(student.state_dict(), out / "student.pt")
    torch.save(student.state_dict(), out / "student.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
