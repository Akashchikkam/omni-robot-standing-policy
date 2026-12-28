"""One policy from two teachers: a single network that both catches shoves and holds a proper stance.

Teachers (privileged, frozen): a RECOVERY teacher (e.g. teacher_v10) and a STAND teacher (e.g. stand_teacher_v8).
Student: its own full network — feel history (13 frames x 75, 0.5 s) -> 13 joint commands; no body info,
no switch. Labels (DAgger): the recovery teacher's action while the body is disturbed (1.5 s after a shove, or
moving > 0.5 m/s, or tilted > 12 deg), then a 1 s blend to the stand teacher's action. The gate uses simulator
truth and exists only while training; the student never sees it.

    .venv/bin/python -u one_student.py --recover runs/teacher_v10_backup --stand runs/stand_teacher_v8_backup \
        --name one_student_v1 --variants 16 --steps 8000000
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from stable_baselines3.common.vec_env import SubprocVecEnv

from rma_student import Teacher, HISTORY, STRIDE
from train import RANDOMIZE, make_env

DISTURBED_S, BLEND_S = 1.5, 1.0


class OnePolicy(nn.Module):
    """Feel history -> action. Conv over the 13-frame history + MLP on the newest frame."""
    def __init__(self, frame_dim=75, history=HISTORY, act_dim=13):
        super().__init__()
        self.frame_dim, self.history = frame_dim, history
        self.conv = nn.Sequential(
            nn.Conv1d(frame_dim, 64, kernel_size=1), nn.ELU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1), nn.ELU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1), nn.ELU(),
        )
        with torch.no_grad():
            n = self.conv(torch.zeros(1, frame_dim, history)).numel()
        self.enc = nn.Sequential(nn.Flatten(), nn.Linear(n, 128), nn.ELU())
        self.mlp = nn.Sequential(nn.Linear(128 + frame_dim, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(),
                                 nn.Linear(256, act_dim))

    def forward(self, hist):   # hist: [B, history*frame], newest frame first, normalized
        x = hist.reshape(hist.shape[0], self.history, self.frame_dim)
        z = self.enc(self.conv(x.transpose(1, 2)))
        return self.mlp(torch.cat([z, x[:, 0]], dim=1))


def load_one_policy(run):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    net = OnePolicy(frame_dim=cfg.get("frame_dim", 75), history=cfg.get("history", HISTORY))
    net.load_state_dict(torch.load(run / "policy.pt", map_location="cpu"))
    net.eval()
    norm = np.load(run / "hist_norm.npz")
    mean, std = torch.tensor(norm["mean"]), torch.tensor(norm["std"])
    lim = float(cfg["action_limit"])
    a = cfg.get("args") or {}
    if a.get("both_sides"):                     # §5.114 mean of the answer for the robot and for its mirror image: left = right exactly
        from mirror import mirror_act_np, mirror_obs_np
        frame, angle = cfg.get("frame_dim", 75), bool(a.get("angle_language"))

        def act_both(obs):
            o = np.asarray(obs, np.float32)
            with torch.no_grad():
                x = torch.tensor(np.stack([o, mirror_obs_np(o, angle, frame)]), dtype=torch.float32)
                y = net(torch.clamp((x - mean) / std, -10, 10)).numpy()
            return np.clip(0.5 * (y[0] + mirror_act_np(y[1])), -lim, lim)

        return act_both, "policy.pt", cfg

    def act(obs):
        with torch.no_grad():
            o = torch.tensor(obs, dtype=torch.float32)[None]
            return torch.clamp(net(torch.clamp((o - mean) / std, -10, 10)), -lim, lim)[0].numpy()

    return act, "policy.pt", cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recover", required=True)
    ap.add_argument("--stand", required=True)
    ap.add_argument("--name", default="one_student_v1")
    ap.add_argument("--hist-norm-from", default="runs/feel_v1_backup")
    ap.add_argument("--robot", default="g1fast,h1,asimov,g1fast,h1,g1fast,h1,asimov")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=8_000_000)
    ap.add_argument("--push-start", type=float, default=0.6)
    ap.add_argument("--push-end", type=float, default=1.6)
    ap.add_argument("--push-prob", type=float, default=0.01)
    ap.add_argument("--quiet-frac", type=float, default=0.4)
    ap.add_argument("--bad-start", type=float, default=0.3)
    ap.add_argument("--bad-wide-max", type=float, default=0.4)
    ap.add_argument("--variants", type=int, default=16)
    ap.add_argument("--beta-frac", type=float, default=0.5, help="teacher-driven share decays 1 -> 0 over this fraction")
    ap.add_argument("--init", default=None, help="start from this run's policy.pt")
    ap.add_argument("--variant-joints", action="store_true", help="body variants with per-motor weak/strong factors")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    rec, std_t = Teacher(args.recover), Teacher(args.stand)
    limit = min(rec.limit, std_t.limit)
    json.dump({"type": "one_student", "recover_teacher": args.recover, "stand_teacher": args.stand, "task": "recover",
               "action_limit": limit, "robot": args.robot, "randomize": RANDOMIZE, "history": HISTORY,
               "history_stride": STRIDE, "feel": True, "priv": False, "joint_limits": None,
               "variants": args.variants, "variant_joints": args.variant_joints, "init": args.init,
               "start_calm": True, "quiet_frac": args.quiet_frac, "bad_start": args.bad_start},
              open(out / "config.json", "w"))

    import pickle
    vn = pickle.load(open(Path(args.hist_norm_from) / "vecnormalize.pkl", "rb"))
    frame = 75
    h_mean = torch.tensor(np.tile(vn.obs_rms.mean[:frame], HISTORY), dtype=torch.float32)
    h_std = torch.tensor(np.tile(np.sqrt(vn.obs_rms.var[:frame] + vn.epsilon), HISTORY), dtype=torch.float32)
    np.savez(out / "hist_norm.npz", mean=h_mean.numpy(), std=h_std.numpy())

    bodies = (args.robot.split(",") * args.envs)[:args.envs]
    print("bodies per env:", bodies, flush=True)
    venv = SubprocVecEnv([make_env(i, args.seed, "recover", limit, bodies[i], True, HISTORY, STRIDE, True, False, None)
                          for i in range(args.envs)])
    if args.variants:
        for i in range(venv.num_envs):
            venv.env_method("set_variants", args.variants, 7000 + args.seed * 1000 + i, args.variant_joints, indices=[i])
    venv.env_method("set_push", args.push_prob, args.push_start)
    venv.env_method("set_quiet_frac", args.quiet_frac)
    venv.env_method("set_bad_start", args.bad_start, args.bad_wide_max, True)

    net = OnePolicy()
    if args.init:
        net.load_state_dict(torch.load(Path(args.init) / "policy.pt", map_location="cpu"))
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    BUF = 400_000
    data_h, data_a = None, None
    buf_h, buf_a = [], []
    obs = venv.reset()
    priv = np.array(venv.env_method("_privileged"))
    dis_steps, blend_steps = int(DISTURBED_S / 0.02), int(BLEND_S / 0.02)
    calm = np.full(args.envs, float(blend_steps))   # steps since last "disturbed"; episodes start in STAND mode
    since_push = np.full(args.envs, 10_000)
    steps, ep_lens, cur_len, losses, stand_share = 0, [], np.zeros(args.envs), [], []
    t0, last_print = time.time(), 0
    dis_steps, blend_steps = int(DISTURBED_S / 0.02), int(BLEND_S / 0.02)
    while steps < args.steps:
        frac = steps / args.steps
        beta = max(0.0, 1.0 - frac / args.beta_frac)
        speed = args.push_start + min(1.0, frac / 0.7) * (args.push_end - args.push_start)
        if steps % 30_000 < args.envs:
            venv.env_method("set_push", args.push_prob, round(speed, 2))
        with torch.no_grad():
            o = torch.tensor(obs, dtype=torch.float32)
            p = torch.tensor(priv, dtype=torch.float32)
            base = o[:, :rec.base]
            a_rec = rec.act(base, rec.body_code(p))
            a_std = std_t.act(base, std_t.body_code(p))
            lin = np.linalg.norm(obs[:, 6:8], axis=1)
            tilt = np.degrees(np.arccos(np.clip(-obs[:, 2], -1, 1)))
            disturbed = (since_push < dis_steps) | (lin > 0.5) | (tilt > 12.0)
            calm = np.where(disturbed, 0, calm + 1)
            w = torch.tensor(np.clip(calm / blend_steps, 0, 1), dtype=torch.float32)[:, None]
            label = (1 - w) * a_rec + w * a_std
            a_st = net(torch.clamp((o - h_mean) / h_std, -10, 10))
            drive = torch.where(torch.rand(args.envs, 1) < beta, label, a_st).clamp(-limit, limit).numpy()
        stand_share.append(float(w.mean()))
        buf_h.append(obs.copy()); buf_a.append(label.numpy())
        obs, _, dones, infos = venv.step(drive)
        priv = np.array([inf["priv"] for inf in infos])
        since_push = np.array([inf["since_push"] for inf in infos])
        cur_len += 1
        for i, d in enumerate(dones):
            if d:
                priv[i] = venv.env_method("_privileged", indices=[i])[0]
                since_push[i], calm[i] = 10_000, blend_steps
                ep_lens.append(cur_len[i] * 0.02)
                cur_len[i] = 0
        steps += args.envs

        if len(buf_h) * args.envs >= 4096:
            H = torch.tensor(np.concatenate(buf_h), dtype=torch.float32)
            A = torch.tensor(np.concatenate(buf_a), dtype=torch.float32)
            data_h = H if data_h is None else torch.cat([data_h, H])[-BUF:]
            data_a = A if data_a is None else torch.cat([data_a, A])[-BUF:]
            buf_h, buf_a = [], []
            for _ in range(8):
                idx = torch.randint(0, data_h.shape[0], (1024,))
                pred = net(torch.clamp((data_h[idx] - h_mean) / h_std, -10, 10))
                loss = ((pred - data_a[idx]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())

        if steps - last_print >= 50_000:
            last_print = steps
            lens = np.mean(ep_lens[-60:]) if ep_lens else float("nan")
            print(f"[{steps:>9,} steps | {steps / (time.time() - t0):,.0f}/s] mean episode {lens:5.1f}s / 20s, "
                  f"imitation loss {np.mean(losses[-100:]) if losses else float('nan'):.4f}, "
                  f"teacher-driven {beta:.2f}, stand-label share {np.mean(stand_share[-2000:]):.2f}, "
                  f"push {speed:.2f} m/s", flush=True)
            torch.save(net.state_dict(), out / "policy.pt")
    torch.save(net.state_dict(), out / "policy.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
