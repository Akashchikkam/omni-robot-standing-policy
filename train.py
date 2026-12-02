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


def make_env(rank, seed, task="stand", action_limit=1.0, robot="asimov", randomize=False, history=1,
             history_stride=1, feel=False, priv=False, joint_limits=None):
    def _f():
        env = AsimovStandEnv(task=task, action_limit=action_limit, robot=robot,
                             randomize=RANDOMIZE if randomize else None, history=history,
                             history_stride=history_stride, feel=feel, priv=priv, joint_limits=joint_limits)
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


class ActionLimitCurriculum(BaseCallback):
    """Widen the env's action clip linearly from start to end over the first half of training."""
    def __init__(self, total, start, end):
        super().__init__()
        self.total, self.start, self.end, self.last = total, start, end, None

    def _on_step(self):
        frac = min(1.0, self.model.num_timesteps / (0.5 * self.total))
        lim = round(self.start + frac * (self.end - self.start), 2)
        if lim != self.last:
            self.training_env.env_method("set_action_limit", lim)
            self.logger.record("curriculum/action_limit", lim)
            self.last = lim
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


def new_ppo(venv, seed, encoder=None, priv_encoder=None):
    """encoder: (frame_dim, history) -> feel_net.HistoryEncoder in front of the MLPs.
    priv_encoder: (base_dim, priv_dim) -> feel_net.PrivEncoder (RMA teacher)."""
    pk = dict(net_arch=dict(pi=[256, 128, 64], vf=[256, 128, 64]),
              activation_fn=torch.nn.ELU, log_std_init=-1.0)
    if encoder:
        from feel_net import HistoryEncoder
        pk.update(features_extractor_class=HistoryEncoder,
                  features_extractor_kwargs=dict(frame_dim=encoder[0], history=encoder[1]))
    if priv_encoder:
        from feel_net import PrivEncoder
        pk.update(features_extractor_class=PrivEncoder,
                  features_extractor_kwargs=dict(base_dim=priv_encoder[0], priv_dim=priv_encoder[1]))
    return PPO(
        "MlpPolicy", venv,
        n_steps=1024, batch_size=2048, n_epochs=5,
        learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
        ent_coef=0.0, max_grad_norm=1.0, seed=seed, device="cpu",
        policy_kwargs=pk, verbose=0,
    )


def warm_start_teacher(resume, venv, args, bodies):
    """Plain 49-input policy -> RMA teacher [base 49 | privileged 8], starting from identical behaviour.
    The body-code columns of the first MLP layer start at zero; privileged-input normalization comes
    from a short pre-roll of the old policy on each body."""
    import pickle
    from policy import load_policy
    from stand_env import PRIV_DIM
    old_vn = pickle.load(open(Path(resume) / "vecnormalize.pkl", "rb"))
    base = old_vn.obs_rms.mean.shape[0]
    act, _, _ = load_policy(resume)
    privs = []
    for body in dict.fromkeys(bodies):
        e = AsimovStandEnv(task=args.task, action_limit=args.action_limit, robot=body, priv=True,
                           randomize=RANDOMIZE if args.randomize else None)
        for ep in range(60):
            _, info = e.reset(seed=1000 + ep)
            privs.append(info["priv"])
    privs = np.array(privs)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
    venv.obs_rms.mean = np.concatenate([old_vn.obs_rms.mean, privs.mean(0)])
    venv.obs_rms.var = np.concatenate([old_vn.obs_rms.var, privs.var(0) + 1e-2])
    venv.obs_rms.count = old_vn.obs_rms.count
    venv.ret_rms = old_vn.ret_rms
    old = PPO.load(str(Path(resume) / "final_model.zip"), device="cpu")
    model = new_ppo(venv, args.seed, priv_encoder=(base, PRIV_DIM))
    old_sd, new_sd = old.policy.state_dict(), model.policy.state_dict()
    for k, v in new_sd.items():
        if k not in old_sd:
            continue
        ov = old_sd[k]
        if ov.shape == v.shape:
            new_sd[k] = ov.clone()
        else:
            w = torch.zeros_like(v)
            w[:, :ov.shape[1]] = ov
            new_sd[k] = w
    model.policy.load_state_dict(new_sd)
    with torch.no_grad():
        model.policy.log_std.clamp_(min=-0.8)
    return venv, model


def warm_start_feel(resume, venv, args, bodies):
    """Plain 49-input policy -> feel frames + history encoder, starting from identical behaviour.

    New MLP input = [current frame (49 old + 26 feel), 32 encoder latent]. The 49 old columns of the
    first layer keep their weights; feel and latent columns start at zero. Normalization: old features
    reuse the old stats in every history slot; feel-feature stats come from a short pre-roll of the
    old policy on each body.
    """
    import pickle
    from policy import load_policy
    old_vn = pickle.load(open(Path(resume) / "vecnormalize.pkl", "rb"))
    base = old_vn.obs_rms.mean.shape[0]                        # 49
    act, _, _ = load_policy(resume)
    feats = []
    for body in dict.fromkeys(bodies):                         # unique, in order
        e = AsimovStandEnv(task=args.task, action_limit=args.action_limit, robot=body, feel=True,
                           randomize=RANDOMIZE if args.randomize else None, push_prob=0.01, push_speed=0.6)
        o, _ = e.reset(seed=123)
        for _ in range(1500):
            o, _, te, tr, _ = e.step(act(o[:base]))
            feats.append(o[base:])
            if te or tr:
                o, _ = e.reset()
    feats = np.array(feats)
    frame = venv.observation_space.shape[0] // args.history
    mean = np.concatenate([old_vn.obs_rms.mean, feats.mean(0)])
    var = np.concatenate([old_vn.obs_rms.var, feats.var(0) + 1e-4])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
    venv.obs_rms.mean = np.tile(mean, args.history)
    venv.obs_rms.var = np.tile(var, args.history)
    venv.obs_rms.count = old_vn.obs_rms.count
    venv.ret_rms = old_vn.ret_rms

    old = PPO.load(str(Path(resume) / "final_model.zip"), device="cpu")
    model = new_ppo(venv, args.seed, encoder=(frame, args.history))
    old_sd, new_sd = old.policy.state_dict(), model.policy.state_dict()
    for k, v in new_sd.items():
        if k not in old_sd:
            continue                                            # encoder: fresh init (output unused at start)
        ov = old_sd[k]
        if ov.shape == v.shape:
            new_sd[k] = ov.clone()
        else:                                                   # first MLP layer: pad new inputs with zeros
            w = torch.zeros_like(v)
            w[:, :ov.shape[1]] = ov
            new_sd[k] = w
    model.policy.load_state_dict(new_sd)
    with torch.no_grad():
        model.policy.log_std.clamp_(min=-0.8)
    return venv, model


def expand_history(resume, venv, old_h, new_h, seed):
    """Warm-start a policy with more observation frames from one with fewer.

    Obs layout is [current frame, previous frames...]. The first old_h frames keep their
    trained weights; weights for the added frames start at zero, so the new network
    initially computes exactly what the old one did. Normalization stats for the new
    frames are copied from the current-frame stats (same features, same distribution).
    """
    import pickle
    old_vn = pickle.load(open(Path(resume) / "vecnormalize.pkl", "rb"))
    frame = old_vn.obs_rms.mean.shape[0] // old_h
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
    cur_mean, cur_var = old_vn.obs_rms.mean[:frame], old_vn.obs_rms.var[:frame]
    venv.obs_rms.mean = np.concatenate([old_vn.obs_rms.mean] + [cur_mean] * (new_h - old_h))
    venv.obs_rms.var = np.concatenate([old_vn.obs_rms.var] + [cur_var] * (new_h - old_h))
    venv.obs_rms.count = old_vn.obs_rms.count
    venv.ret_rms = old_vn.ret_rms

    old = PPO.load(str(Path(resume) / "final_model.zip"), device="cpu")
    model = new_ppo(venv, seed)
    old_sd, new_sd = old.policy.state_dict(), model.policy.state_dict()
    for k, v in new_sd.items():
        ov = old_sd[k]
        if ov.shape == v.shape:
            new_sd[k] = ov.clone()
        else:  # first layer of policy / value MLP: [out, in_new] vs [out, in_old]
            assert v.dim() == 2 and v.shape[0] == ov.shape[0], k
            w = torch.zeros_like(v)
            w[:, :ov.shape[1]] = ov
            new_sd[k] = w
    model.policy.load_state_dict(new_sd)
    with torch.no_grad():
        model.policy.log_std.clamp_(min=-0.8)
    return venv, model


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
    ap.add_argument("--task", default="stand", choices=["stand", "recover", "recover2", "recover3", "recover4", "recover5", "recover6", "recover7"],
                    help="recover2 = recover + torque-aware terms; recover3 = recover + posture terms when calm "
                         "(normal stance width, feet side by side and forward, untwisted, on the spot); "
                         "recover4 = recover3 + gradual penalties for twist, toe-out and width; "
                         "recover5 = posture v3: gated by time since last push + stillness penalty; "
                         "recover6 = recover5 + strong untwist rewards (hip/waist yaw, feet forward)")
    ap.add_argument("--quiet-frac", type=float, default=0.0,
                    help="share of episodes with no pushes at all (practise calm standing)")
    ap.add_argument("--action-limit", type=float, default=1.0,
                    help="action range +/- this (x0.25 rad); 2.0 allows bigger steps")
    ap.add_argument("--push-prob", type=float, default=0.01, help="per-step push probability")
    ap.add_argument("--history", type=int, default=1,
                    help="observation frames (current + previous). Resuming a run with fewer frames "
                         "copies its weights and zero-initializes the new inputs")
    ap.add_argument("--history-stride", type=int, default=1, help="control steps between history frames")
    ap.add_argument("--feel", action="store_true",
                    help="muscle feeling (motor torque + tracking error) in every frame, and a conv history "
                         "encoder (feel_net.HistoryEncoder). Resuming a plain run warm-starts exactly.")
    ap.add_argument("--action-limit-start", type=float, default=None,
                    help="start the action clip here and widen it to --action-limit over the first half "
                         "(e.g. 1.0 -> 2.0 when giving a capped policy a wider range)")
    ap.add_argument("--joint-limit", action="append", default=[], metavar="KEYWORD=LIMIT",
                    help="per-joint action limit override, e.g. --joint-limit hip_yaw=3.0 --joint-limit knee=3.0")
    ap.add_argument("--priv", action="store_true",
                    help="RMA teacher: privileged body info as input (training aid only; see rma_student.py)")
    ap.add_argument("--min-std", type=float, default=None,
                    help="when resuming, raise the policy's action std to at least this (re-open exploration)")
    ap.add_argument("--yaw-still", type=float, default=None,
                    help="recover5/6: stand-still penalty per rad/s of turning (default 0.5)")
    ap.add_argument("--bad-start", type=float, default=None,
                    help="share of episodes that start twisted/wide/staggered (practise correcting it)")
    ap.add_argument("--bad-wide-max", type=float, default=None, help="max extra hip roll for bad starts (rad)")
    ap.add_argument("--variants", type=int, default=0, help="train on N varied copies of each robot (new body each episode)")
    ap.add_argument("--variant-joints", action="store_true", help="variants also get per-motor weak/strong factors")
    ap.add_argument("--bad-flat", action="store_true", help="bad starts: wide feet planted flat (ankle roll compensates)")
    ap.add_argument("--w-width", type=float, default=1.0, help="posture: stance-width weight multiplier")
    ap.add_argument("--w-toe", type=float, default=1.0, help="posture: feet-forward weight multiplier")
    ap.add_argument("--w-twist", type=float, default=1.0, help="posture: untwist (hip/waist yaw) weight multiplier")
    ap.add_argument("--torch-threads", type=int, default=1,
                    help="CPU threads for the network update (1 is enough for the plain MLP; "
                         "the history encoder benefits from 3)")
    args = ap.parse_args()
    args.joint_limits = {k: float(v) for k, v in (kv.split("=") for kv in args.joint_limit)} or None

    torch.set_num_threads(args.torch_threads)  # leave the other CPU cores for the simulators
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)

    json.dump({"task": args.task, "action_limit": args.action_limit, "robot": args.robot,
               "randomize": RANDOMIZE if args.randomize else None, "history": args.history,
               "history_stride": args.history_stride, "feel": args.feel, "priv": args.priv,
               "joint_limits": args.joint_limits, "quiet_frac": args.quiet_frac,
               "yaw_still": args.yaw_still, "bad_start": args.bad_start,
               "bad_wide_max": args.bad_wide_max, "bad_flat": args.bad_flat, "variants": args.variants, "variant_joints": args.variant_joints, "w_width": args.w_width, "w_toe": args.w_toe, "w_twist": args.w_twist},
              open(out / "config.json", "w"))
    body_list = ["asimov", "g1"] if args.robot == "mixed" else args.robot.split(",")
    bodies = (body_list * args.envs)[:args.envs]
    print("bodies per env:", bodies, flush=True)
    venv = SubprocVecEnv([make_env(i, args.seed, args.task, args.action_limit, bodies[i], args.randomize,
                                   args.history, args.history_stride, args.feel, args.priv, args.joint_limits)
                          for i in range(args.envs)])
    venv = VecMonitor(venv)
    old_cfg = json.load(open(Path(args.resume) / "config.json")) if args.resume else {}
    old_hist = old_cfg.get("history", 1) if args.resume else None
    if args.resume and args.priv and not old_cfg.get("priv"):
        venv, model = warm_start_teacher(args.resume, venv, args, body_list)
        print(f"Resuming from {args.resume}: + privileged body info (teacher; new parts zero-initialized)",
              flush=True)
    elif args.resume and args.feel and not old_cfg.get("feel"):
        venv, model = warm_start_feel(args.resume, venv, args, body_list)
        print(f"Resuming from {args.resume}: + muscle feel + {args.history}-frame history encoder "
              f"(new parts zero-initialized)", flush=True)
    elif args.resume and old_hist != args.history:
        venv, model = expand_history(args.resume, venv, old_hist, args.history, args.seed)
        print(f"Resuming from {args.resume}: history {old_hist} -> {args.history} frames "
              f"(new inputs zero-initialized)", flush=True)
    elif args.resume:
        venv = VecNormalize.load(str(Path(args.resume) / "vecnormalize.pkl"), venv)
        # VecNormalize.load keeps the spaces pickled with the OLD run; use the new env's spaces
        # (before this fix, --action-limit 2.0 silently stayed at the pickled +/-1).
        venv.action_space = venv.venv.action_space
        venv.observation_space = venv.venv.observation_space
        venv.training = True
        # spaces may differ from the resumed run (e.g. wider action range): override them
        model = PPO.load(str(Path(args.resume) / "final_model.zip"), env=venv, device="cpu",
                         custom_objects={"action_space": venv.action_space,
                                         "observation_space": venv.observation_space})
        if args.task == "recover":
            # re-open exploration so it can discover stepping (stand policy had narrowed it)
            with torch.no_grad():
                model.policy.log_std.clamp_(min=-0.8)
        if args.min_std:
            with torch.no_grad():
                model.policy.log_std.clamp_(min=float(np.log(args.min_std)))
        print(f"Resuming from {args.resume} (action std {model.policy.log_std.exp().mean():.2f})", flush=True)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = None
    if args.variants:
        for i in range(venv.num_envs):
            venv.env_method("set_variants", args.variants, args.seed * 1000 + i, args.variant_joints, indices=[i])
    venv.env_method("set_push", args.push_prob, args.push_start)
    if args.quiet_frac:
        venv.env_method("set_quiet_frac", args.quiet_frac)
    if args.yaw_still is not None:
        venv.env_method("set_yaw_still", args.yaw_still)
    if args.bad_start:
        venv.env_method("set_bad_start", args.bad_start, args.bad_wide_max, args.bad_flat)
    if args.w_width != 1.0 or args.w_toe != 1.0 or args.w_twist != 1.0:
        venv.env_method("set_posture_weights", args.w_width, args.w_toe, args.w_twist)
    if args.action_limit_start is not None:
        venv.env_method("set_action_limit", args.action_limit_start)  # before the very first step

    model = model or new_ppo(venv, args.seed)
    model.set_logger(configure(str(out), ["csv", "tensorboard"]))
    every = max(50_000 // args.envs, 1)
    callbacks = [
        CheckpointCallback(save_freq=every * 4, save_path=str(out / "checkpoints"), name_prefix="ppo"),
        SaveNormCallback(out, every),
        PushCurriculum(args.steps, args.push_prob, args.push_start, args.push_end),
    ]
    if args.action_limit_start is not None:
        top = max([args.action_limit] + list((args.joint_limits or {}).values()))
        callbacks.append(ActionLimitCurriculum(args.steps, args.action_limit_start, top))
    print(f"Training {args.steps:,} steps with {args.envs} envs -> {out}", flush=True)
    model.learn(total_timesteps=args.steps, callback=callbacks, reset_num_timesteps=True)
    model.save(str(out / "final_model"))
    venv.save(str(out / "vecnormalize.pkl"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
