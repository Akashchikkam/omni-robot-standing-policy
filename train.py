"""Train a standing policy with PPO on CPU (works on an 8 GB M1).

    .venv/bin/python train.py --steps 3000000 --envs 6

Outputs go to runs/<name>/: checkpoints, vecnormalize.pkl, final_model.zip, progress.csv.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from stand_env import AsimovStandEnv


RANDOMIZE = {"mass": 0.15, "friction": 0.4, "kp": 0.15, "torque": 0.15}


def make_env(rank, seed, task="stand", action_limit=1.0, robot="asimov", randomize=False):
    def _f():
        env = AsimovStandEnv(task=task, action_limit=action_limit, robot=robot,
                             randomize=RANDOMIZE if randomize else None)
        env.reset(seed=seed + rank)
        return env
    return _f


class SaveNormCallback(BaseCallback):
    """Save VecNormalize stats alongside every checkpoint and print a short status line."""
    def __init__(self, out, every):
        super().__init__()
        self.out, self.every, self.t0 = out, every, time.time()

    def _on_step(self):
        if self.n_calls % self.every == 0:
            self.model.get_vec_normalize_env().save(str(self.out / "vecnormalize.pkl"))
            ep = self.model.ep_info_buffer
            if ep:
                lens = np.mean([e["l"] for e in ep]) * 0.02
                rew = np.mean([e["r"] for e in ep])
                sps = self.num_timesteps / (time.time() - self.t0)
                print(f"[{self.num_timesteps:>9,} steps | {sps:,.0f}/s] mean episode {lens:5.1f}s / 20s, reward {rew:7.1f}, "
                      f"push {self.training_env.get_attr('push_speed')[0]:.2f} m/s", flush=True)
        return True


class PushCurriculum(BaseCallback):
    """Ramp push speed linearly from start to end over the first 70% of training."""
    def __init__(self, total, prob, start, end):
        super().__init__()
        self.total, self.prob, self.start, self.end, self.last = total, prob, start, end, None

    def _on_step(self):
        frac = min(1.0, self.model.num_timesteps / (0.7 * self.total)) if self.total else 1.0
        speed = round(self.start + frac * (self.end - self.start), 2)
        if speed != self.last:
            self.training_env.env_method("set_push", self.prob, speed)
            self.logger.record("curriculum/push_speed", speed)
            self.last = speed
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--envs", type=int, default=6)
    ap.add_argument("--name", default="stand_v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", help="run dir to continue from, e.g. runs/stand_v1")
    ap.add_argument("--push-start", type=float, default=0.6, help="push speed (m/s) at start")
    ap.add_argument("--push-end", type=float, default=0.6, help="push speed (m/s) reached at 70%% of training")
    ap.add_argument("--robot", default="asimov",
                    help="asimov | g1 | h1 | mixed (=asimov,g1) | comma list, e.g. asimov,g1,h1 "
                         "(parallel envs cycle through the list)")
    ap.add_argument("--randomize", action="store_true",
                    help="hidden per-episode body variation: link masses, friction, motor kp/kd, torque limits")
    ap.add_argument("--task", default="stand", choices=["stand", "recover"])
    ap.add_argument("--action-limit", type=float, default=1.0,
                    help="action range +/- this (x0.25 rad); 2.0 allows bigger steps")
    ap.add_argument("--push-prob", type=float, default=0.01, help="per-step push probability")
    args = ap.parse_args()

    torch.set_num_threads(1)  # leave CPU cores for the simulators
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)

    json.dump({"task": args.task, "action_limit": args.action_limit, "robot": args.robot,
               "randomize": RANDOMIZE if args.randomize else None},
              open(out / "config.json", "w"))
    body_list = ["asimov", "g1"] if args.robot == "mixed" else args.robot.split(",")
    bodies = (body_list * args.envs)[:args.envs]
    print("bodies per env:", bodies, flush=True)
    venv = SubprocVecEnv([make_env(i, args.seed, args.task, args.action_limit, bodies[i], args.randomize)
                          for i in range(args.envs)])
    venv = VecMonitor(venv)
    if args.resume:
        venv = VecNormalize.load(str(Path(args.resume) / "vecnormalize.pkl"), venv)
        venv.training = True
        # spaces may differ from the resumed run (e.g. wider action range): override them
        model = PPO.load(str(Path(args.resume) / "final_model.zip"), env=venv, device="cpu",
                         custom_objects={"action_space": venv.action_space,
                                         "observation_space": venv.observation_space})
        if args.task == "recover":
            # re-open exploration so it can discover stepping (stand policy had narrowed it)
            with torch.no_grad():
                model.policy.log_std.clamp_(min=-0.8)
        print(f"Resuming from {args.resume} (action std {model.policy.log_std.exp().mean():.2f})", flush=True)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = None
    venv.env_method("set_push", args.push_prob, args.push_start)

    model = model or PPO(
        "MlpPolicy", venv,
        n_steps=1024, batch_size=2048, n_epochs=5,
        learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        ent_coef=0.0, max_grad_norm=1.0, seed=args.seed, device="cpu",
        policy_kwargs=dict(net_arch=dict(pi=[256, 128, 64], vf=[256, 128, 64]),
                           activation_fn=torch.nn.ELU, log_std_init=-1.0),
        verbose=0,
    )
    model.set_logger(configure(str(out), ["csv", "tensorboard"]))
    every = max(50_000 // args.envs, 1)
    callbacks = [
        CheckpointCallback(save_freq=every * 4, save_path=str(out / "checkpoints"), name_prefix="ppo"),
        SaveNormCallback(out, every),
        PushCurriculum(args.steps, args.push_prob, args.push_start, args.push_end),
    ]
    print(f"Training {args.steps:,} steps with {args.envs} envs -> {out}", flush=True)
    model.learn(total_timesteps=args.steps, callback=callbacks, reset_num_timesteps=True)
    model.save(str(out / "final_model"))
    venv.save(str(out / "vecnormalize.pkl"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
