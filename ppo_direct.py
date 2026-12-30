"""Round 3: PPO directly on the single policy (no teachers), on a pool of extreme-randomized bodies.

Ideas taken from LocoFormer / URMAv2 (methodology only, our own code):
  * the POLICY sees only its own senses (0.5 s feel history, same network as one_student); no body ID;
  * the CRITIC is privileged: it also gets body facts (mass, size, motors, difficulty d) -> better value estimates;
  * many bodies: 9 training robots x 25 bodies each (build_pool.py), a new body every episode;
  * performance-based curriculum per robot: the largest difficulty d drawn rises when that robot's bodies
    survive, and falls when they don't;
  * the body's hidden parameters (mass, friction, motor strength) can also change mid-episode;
  * longer episodes (40 s) so slow drifts (G1's slow foot slide) are seen and punished.
Starts from one_student_v3 (warm start); first the critic alone learns, then the policy, with low exploration
noise, a small learning rate and a KL limit so the stance it already has isn't wrecked.

    .venv/bin/python -u ppo_direct.py --init runs/one_student_v3_backup --name ppo_omni_v1 --steps 20000000
"""
import argparse
import collections
import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from stable_baselines3.common.vec_env import SubprocVecEnv

from mirror import Mirror, mirror_obs_np
from one_student import OnePolicy
from rma_student import HISTORY, STRIDE
from train import RANDOMIZE, make_env

TRAIN_BASES = ["asimov", "g1fast", "h1", "n1", "berkeley", "apollo"]   # unseen: robots.UNSEEN (R1, H1-2, H2, T1, Adam Lite, OP3)
CPRIV_DIM = 16


class Critic(nn.Module):
    def __init__(self, obs_dim, priv_dim=CPRIV_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim + priv_dim, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                                 nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1))

    def forward(self, obs_n, priv_n):
        return self.net(torch.cat([obs_n, priv_n], dim=1)).squeeze(-1)


class RunningStat:
    def __init__(self, shape=()):
        self.mean, self.var, self.n = np.zeros(shape), np.ones(shape), 1e-4

    def update(self, x):
        x = np.asarray(x, np.float64).reshape(-1, *self.mean.shape)
        bm, bv, bn = x.mean(0), x.var(0), x.shape[0]
        d, tot = bm - self.mean, self.n + bn
        self.mean = self.mean + d * bn / tot
        self.var = (self.var * self.n + bv * bn + d ** 2 * self.n * bn / tot) / tot
        self.n = tot


# run settings that change state values: resuming with any of them changed needs a critic warm-up (§5.51)
VALUE_KEYS = dict(gamma=0.99, episode_s=40.0, bases=None, pool=None, stance="", spread_pen=0.0, slide_pen=0.0,
                  fall_pen=50.0, noise_scale="", ladder="", reality=0.0, knee_bend=0.0, push_calm="", flat_feet=0.0, flat_w=0.5, up_w=0.3,
                  quiet_w=2.5, foot_level=0.0, foot_cap="0.5",
                  angle_language=False, foot_level_roll=False, cmd_scale=False, body_est=0.0, even_w=0.0,
                  exact_share=0.0, share_floor=0.0, ckpt_every=0,
                  push_speed_ramp="", push_ramp_steps=0, step_recovery=False, shove_explore=1.0,
                  step_recovery_v2=False, walk=False, walk_clock=False,
                  step_only=False, step_motion=False, weight_first=False, own_shift=False, shift_roll=False, wait_free=False, fall_pen_step=None, stand_from="", land_wide=0.0, catch=0.0, formula=1.0, walk_back=0.0, alone=0.0, hold_speed=False, straight=0.0, both_sides=False, walk_dirs=False, feet_w=0.0, smooth_w=0.0, avg_policy=0.0, side_steps=0.0, step_w=0.0, noise_hold=0.0, dir_mix=None, walk_table=False, walk_ramp="0:1", speed_line=False, body_setup=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="runs/one_student_v3_backup")
    ap.add_argument("--fresh", action="store_true", help="NEW policy: random weights (only the network shape and the "
                    "sensor normalisation come from --init) (§5.60)")
    ap.add_argument("--angle-language", action="store_true", help="joints seen as absolute angles, 180 deg = straight, "
                    "same on every robot (§5.60); needs --fresh")
    ap.add_argument("--body-est", type=float, default=0.0, help="weight of the body-recognition loss (§5.65): a head on "
                    "the policy's history encoder must predict the body's mass, height and motor stiffness/strength "
                    "from the last 0.5 s of sensing, on every body in the pool; 0 = off")
    ap.add_argument("--cmd-scale", action="store_true", help="command range per joint scaled by motor softness in body "
                    "units, same rule on every robot (§5.64)")
    ap.add_argument("--foot-level-roll", action="store_true", help="foot levelling on ankle ROLL only (toe push left to "
                    "the policy)")
    ap.add_argument("--resume", default=None, help="continue a ppo_direct run (policy, critic, noise, curriculum)")
    ap.add_argument("--name", default="ppo_omni_v1")
    ap.add_argument("--pool", default="bodies/pool_v1")
    ap.add_argument("--bases", default=",".join(TRAIN_BASES))
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=20_000_000)
    ap.add_argument("--rollout", type=int, default=512, help="steps per env per update")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--lr-actor", type=float, default=5e-5)
    ap.add_argument("--lr-critic", type=float, default=3e-4)
    ap.add_argument("--std", type=float, default=0.15, help="starting exploration noise (action units)")
    ap.add_argument("--target-kl", type=float, default=0.01)
    ap.add_argument("--critic-warmup", type=int, default=40, help="updates where only the critic learns")
    ap.add_argument("--episode-s", type=float, default=40.0)
    ap.add_argument("--beta0", type=float, default=0.2, help="starting curriculum difficulty per robot")
    ap.add_argument("--push-prob", type=float, default=0.004)
    ap.add_argument("--push-speed", type=float, default=0.6)
    ap.add_argument("--quiet-frac", type=float, default=0.4)
    ap.add_argument("--bad-start", type=float, default=0.3)
    ap.add_argument("--mid-change", type=float, default=0.002, help="per-step chance the hidden body params change")
    ap.add_argument("--need-sampling", action="store_true",
                    help="robots that struggle get more training data, robots that already stand get less (min share --min-share)")
    ap.add_argument("--min-share", type=float, default=0.05, help="smallest share of steps any robot keeps")
    ap.add_argument("--slide-pen", type=float, default=0.0, help="penalty per m/s of a foot sliding on the floor")
    ap.add_argument("--spread-pen", type=float, default=0.0, help="penalty per m of feet too wide/staggered (>3 cm)")
    ap.add_argument("--mirror-w", type=float, default=0.0,
                    help="left/right symmetry loss: actor(mirror(obs)) should equal mirror(actor(obs))")
    ap.add_argument("--com-w", type=float, default=0.0, help="reward for the capture point (CoM + v/omega) over the feet")
    ap.add_argument("--com-sigma2", type=float, default=0.003, help="width of the capture-point reward (in pelvis heights^2)")
    ap.add_argument("--max-share", type=float, default=1.0, help="largest share of steps any robot gets")
    ap.add_argument("--focus", default="", help="comma list of robots allowed a bigger cap (--focus-share)")
    ap.add_argument("--focus-share", type=float, default=None, help="cap for --focus robots (default: --max-share)")
    ap.add_argument("--harness", default="", help="support harness per robot, e.g. 'apollo:1.0' (fades as it learns)")
    ap.add_argument("--until-stands", default="", help="stop once this robot stands 40 s in >=80%% of its last 40 "
                    "episodes with no harness and its ladder at 1, e.g. apollo (§5.47)")
    ap.add_argument("--harness-step", type=float, default=0.1, help="harness change per fade decision")
    ap.add_argument("--cache", type=int, default=4, help="bodies kept in memory per env")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="recover7", help="reward: recover7 (old) or recover8 (pay for standing properly)")
    ap.add_argument("--flat-feet", type=float, default=0.0, help="sole tilt scale in degrees for the flat-feet "
                    "bonus (up to 0.5/step while quietly standing, §5.57); 0 = off")
    ap.add_argument("--up-w", type=float, default=0.3, help="pay per step for just being up (§5.58)")
    ap.add_argument("--quiet-w", type=float, default=2.5, help="pay per step for quiet standing (§5.58)")
    ap.add_argument("--foot-level", type=float, default=0.0, help="built-in foot levelling gain, same on every robot: "
                    "ankles keep a floor-touching sole flat (§5.59); 0 = off")
    ap.add_argument("--foot-cap", default="0.5", help="foot-levelling correction limit (rad); 'a:b' ramps it from a to b "
                    "over --foot-cap-ramp steps, all robots, so policies adapt gradually (§5.59)")
    ap.add_argument("--foot-cap-ramp", type=int, default=0, help="steps over which --foot-cap goes from a to b")
    ap.add_argument("--flat-w", type=float, default=0.5, help="flat-feet bonus per step at perfectly flat soles")
    ap.add_argument("--push-speed-ramp", default="", help="shove ladder (§5.74): 'a:b' raises the top shove speed from "
                    "a to b m/s (x sqrt(height / 0.75 m), same rule for all) over --push-ramp-steps")
    ap.add_argument("--push-ramp-steps", type=int, default=0)
    ap.add_argument("--step-recovery", action="store_true", help="teach recovery steps after shoves: longer free "
                    "window, capture-point reward, flat landing (§5.75)")
    ap.add_argument("--step-recovery-v2", action="store_true", help="recovery v2 (§5.76): reward where a foot LANDS vs "
                    "the capture point, cost for > 0.4 s on one leg after a shove")
    ap.add_argument("--shove-explore", type=float, default=1.0, help="exploration noise x this for 1.5 s after a shove (§5.75)")
    ap.add_argument("--walk", action="store_true", help="WALKING (§5.77): the policy senses a command (forward, sideways, "
                    "turn; body units) and is paid for following it; a zero command = the standing reward")
    ap.add_argument("--walk-clock", action="store_true", help="stepping rhythm (§5.78): a stride clock as 2 more inputs "
                    "and a reward for feet that follow it; wider speed reward")
    ap.add_argument("--step-motion", action="store_true", help="§5.83 the controller moves the lifting leg by the step "
                    "table (pitch only); the policy balances on top and is paid for the CoM's sway (§5.84)")
    ap.add_argument("--walk-table", action="store_true", help="§5.97 one task, forward speed (0 = step in place): the step table "
                    "swings the legs forward too, and the harness fades on falls while walking only")
    ap.add_argument("--body-setup", action="store_true", help="§5.101 same setup rules for every robot: least motor stiffness and "
                    "most stance width in body units, weight shift limit from the stance width")
    ap.add_argument("--speed-line", action="store_true", help="§5.98 speed pay = share of the asked speed reached (straight line)")
    ap.add_argument("--land-wide", type=float, default=0.0, help="§5.95 the lifting leg's hip rolls outward by this x the "
                    "missing foot distance, so the foot lands near its stand width")
    ap.add_argument("--feet-w", type=float, default=0.0, help="§5.116 cost for feet wider apart than the robot's own stand pose while walking")
    ap.add_argument("--smooth-w", type=float, default=0.0, help="§5.116 smooth commands: the policy's own answer (without the exploration noise) should lie between its answers one tick before and after")
    ap.add_argument("--avg-policy", type=float, default=0.0, help="§5.116 save the running average of the policy over the updates (0.99 = the last ~100)")
    ap.add_argument("--dir-mix", type=float, nargs=5, default=None, help="§5.117 shares of forward, back, sideways, turn, forward + turn commands")
    ap.add_argument("--step-w", type=float, default=0.0, help="§5.118 pay for each step as the foot gets to the asked place (per step)")
    ap.add_argument("--noise-hold", type=float, default=0.0, help="§5.118 half of the exploration noise lasts: its share kept per tick (0.93 = ~0.3 s); the size of the noise stays the same")
    ap.add_argument("--side-steps", type=float, default=0.0, help="§5.117 size of the step table's sideways step (1 = as asked, times --formula); above 0 land-wide also knows the asked step")
    ap.add_argument("--walk-dirs", action="store_true", help="§5.115 commands and pay in all directions: forward, back, sideways, turn")
    ap.add_argument("--both-sides", action="store_true", help="§5.114 the policy answers for the robot and for its mirror image, the mean is used (no left/right bias)")
    ap.add_argument("--straight", type=float, default=0.0, help="§5.113 pay for keeping the heading and not sliding sideways while walking")
    ap.add_argument("--hold-speed", action="store_true", help="§5.111 speed pay also for asked speed 0, and below 0 when moving the wrong way")
    ap.add_argument("--alone", type=float, default=0.0, help="§5.110 share of the episodes with no support, started from standing")
    ap.add_argument("--walk-back", type=float, default=0.0, help="§5.109 share of the walking commands that go backward (at most half the forward speed)")
    ap.add_argument("--formula", type=float, default=1.0, help="§5.108 share of the step table's joint moves (and of the pay for its pose); "
                    "the policy does the rest")
    ap.add_argument("--catch", type=float, default=0.0, help="§5.107 the lifted foot lands toward the fall: this x where a body moving "
                    "too fast comes to rest (0 = off)")
    ap.add_argument("--harness-gentle", action="store_true", help="§5.95 below 0.3 the harness fades by 0.05 at a time, and it "
                    "comes back (from 0 too) as soon as a robot survives < 60 %% of the episode")
    ap.add_argument("--shift-roll", action="store_true", help="§5.93 the step table also shifts the weight over the "
                    "standing foot: hip + ankle roll grows until the balance point is there")
    ap.add_argument("--wait-free", action="store_true", help="§5.93 waiting earns only the shift's progress, for half a stride")
    ap.add_argument("--fall-pen-step", type=float, default=None, help="§5.93 cost of a fall while told to step")
    ap.add_argument("--stand-from", default="", help="§5.93 --stand-keep copies the standing of this run (default: the start)")
    ap.add_argument("--own-shift", action="store_true", help="§5.91 the harness does not push sideways while the robot "
                    "waits for its weight shift: the policy has to shift the weight itself")
    ap.add_argument("--stand-keep", type=float, default=0.0, help="§5.88 weight of a loss that keeps the commands for "
                    "'stand still' as they were in the starting policy, so learning to step does not wear standing away")
    ap.add_argument("--weight-first", action="store_true", help="§5.88 with --step-motion: a foot is lifted only once the "
                    "balance point is over toward the other foot; until then the rhythm waits")
    ap.add_argument("--step-only", action="store_true", help="walking stage 1 (§5.79): commands are only 'stand' or "
                    "'step in place' to the rhythm (needs --walk --walk-clock)")
    ap.add_argument("--std-reset", type=float, default=0.0, help="exploration noise set to this after resuming (0 = keep)")
    ap.add_argument("--walk-ramp", default="0:1", help="command range as a fraction of stand_env.WALK_MAX, 'a:b' over --walk-ramp-steps")
    ap.add_argument("--walk-ramp-steps", type=int, default=1)
    ap.add_argument("--walk-stand-p", type=float, default=0.3, help="share of commands that are 'stand still'")
    ap.add_argument("--exact-share", type=float, default=0.0, help="share of a real robot's episodes on its exact real "
                    "model instead of a variant (§5.73)")
    ap.add_argument("--share-floor", type=float, default=0.0, help="every robot except the generated bodies gets at "
                    "least this share of the training steps, however well it does (§5.73)")
    ap.add_argument("--ckpt-every", type=int, default=0, help="also keep a copy of the policy every N steps "
                    "(runs/<name>/ckpt_<steps>/), for testing checkpoints (§5.73)")
    ap.add_argument("--even-w", type=float, default=0.0, help="bonus per step for equal weight on both feet and the CoM "
                    "centred between them while standing quietly, all robots (§5.70); 0 = off")
    ap.add_argument("--push-calm", default="", help="per robot 'base:first_s:gap_s', e.g. 'apollo:8:5': no shove "
                    "in the first first_s seconds, >= gap_s between shoves (§5.55)")
    ap.add_argument("--knee-bend", type=float, default=0.0, help="min knee bend (rad) for full quiet pay; 0 = off (§5.54)")
    ap.add_argument("--fall-pen", type=float, default=50.0, help="reward lost on a fall")
    ap.add_argument("--reality", type=float, default=0.0, help="max imperfect data level (0..1), see stand_env.set_reality; each robot climbs to it only while it succeeds (§5.46)")
    ap.add_argument("--reset-return-stats", action="store_true", help="on resume: drop the saved reward scale "
                    "(e.g. after a simulation blow-up) and warm the critic up again (§5.45)")
    ap.add_argument("--noise-scale", default="", help="per-robot exploration noise multiplier, e.g. apollo:0.2 (§5.45)")
    ap.add_argument("--gamma", type=float, default=0.99, help="discount; 0.995 looks ~4 s ahead instead of ~2 s (§5.51)")
    ap.add_argument("--stance", default="", help='per-robot stand pose change, JSON, e.g. '
                    '\'{"apollo": {"hip_roll": 0.05, "ankle_roll": 0.05}}\' (§5.50; bench/realgap/play read it from config)')
    ap.add_argument("--ladder", default="", help="robots that start easy (no pushes / bad starts / randomization / imperfect data) and climb with success, e.g. apollo")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    bases = args.bases.split(",")
    from robots import UNSEEN
    assert not set(bases) & set(UNSEEN), f"unseen test robots in --bases: {set(bases) & set(UNSEEN)}"
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    init = Path(args.resume or args.init)
    (out / "hist_norm.npz").unlink(missing_ok=True)       # a read-only copy from a backup would block the rewrite
    shutil.copyfile(init / "hist_norm.npz", out / "hist_norm.npz")   # copyfile: don't copy the backup's read-only mode
    cfg0 = json.loads((init / "config.json").read_text())
    limit = float(cfg0["action_limit"])
    json.dump({"type": "one_student", "trainer": "ppo_direct", "init": args.init, "task": args.task,
               "action_limit": limit, "robot": args.bases, "pool": args.pool, "randomize": RANDOMIZE,
               "history": HISTORY, "history_stride": STRIDE, "feel": True, "priv": False, "joint_limits": None,
               "episode_s": args.episode_s, "frame_dim": 75 + (3 if args.walk else 0) + (2 if args.walk_clock else 0),
               "args": vars(args)}, open(out / "config.json", "w"), indent=1)
    FRAME = 75 + (3 if args.walk else 0) + (2 if args.walk_clock else 0)

    if args.angle_language:                         # joint-angle slots (10..22 of each 75-wide frame): 1.0 = straight
        nz = dict(np.load(out / "hist_norm.npz"))
        fr = len(nz["mean"]) // HISTORY
        for f in range(HISTORY):
            nz["mean"][f * fr + 10:f * fr + 23], nz["std"][f * fr + 10:f * fr + 23] = 1.0, 0.15
        (out / "hist_norm.npz").unlink()
        np.savez(out / "hist_norm.npz", **nz)
    if args.walk:                                   # §5.77/5.78: command (3) + clock (2) slots at the end of every frame
        nz = dict(np.load(out / "hist_norm.npz"))
        old = len(nz["mean"]) // HISTORY
        if old < FRAME:
            fill = {"mean": [0.0] * 5, "std": [0.4, 0.4, 0.4, 1.0, 1.0]}
            nz = {k: np.concatenate([v.reshape(HISTORY, old), np.tile(np.array(fill[k][old - 75:FRAME - 75], np.float32),
                                                                       (HISTORY, 1))], 1).ravel() for k, v in nz.items()}
            (out / "hist_norm.npz").unlink()
            np.savez(out / "hist_norm.npz", **nz)
    norm = np.load(out / "hist_norm.npz")
    h_mean, h_std = torch.tensor(norm["mean"]), torch.tensor(norm["std"])
    nrm = lambda o: torch.clamp((torch.as_tensor(o, dtype=torch.float32) - h_mean) / h_std, -10, 10)

    E = args.envs
    venv = SubprocVecEnv([make_env(i, args.seed, args.task, limit, "asimov", True, HISTORY, STRIDE, True, False, None)
                          for i in range(E)])
    if args.body_setup:
        venv.env_method("set_body_setup", True)
    venv.env_method("set_body_pool", args.pool, bases, args.cache)
    venv.env_method("set_beta", {b: args.beta0 for b in bases})
    venv.env_method("set_episode_seconds", args.episode_s)
    venv.env_method("set_mid_change", args.mid_change)
    venv.env_method("set_push_by_height", True)
    venv.env_method("set_push", args.push_prob, args.push_speed)
    venv.env_method("set_quiet_frac", args.quiet_frac)
    if args.walk:
        venv.env_method("set_walk", True, args.walk_stand_p, 5.0, args.walk_clock, args.step_only)
        venv.env_method("set_step_motion", args.step_motion, args.weight_first, args.own_shift, args.shift_roll, args.land_wide)
        venv.env_method("set_step_pay", args.wait_free, args.fall_pen_step)
        venv.env_method("set_walk_table", args.walk_table, args.speed_line)
        venv.env_method("set_catch", args.catch)
        venv.env_method("set_formula", args.formula)
        venv.env_method("set_walk_back", args.walk_back)
        venv.env_method("set_alone", args.alone)
        venv.env_method("set_hold_speed", args.hold_speed)
        venv.env_method("set_straight", args.straight)
        venv.env_method("set_walk_dirs", args.walk_dirs, args.dir_mix)
        venv.env_method("set_side_steps", args.side_steps)
        venv.env_method("set_step_way", args.step_w)
        venv.env_method("set_feet_w", args.feet_w)
    venv.env_method("set_bad_start", args.bad_start, 0.4, True)
    venv.env_method("set_feet_fix", args.slide_pen, args.spread_pen)
    venv.env_method("set_posture_weights", 2.0, 2.0, 2.0)
    venv.env_method("set_com_weight", args.com_w, args.com_sigma2)
    venv.env_method("set_fall_penalty", args.fall_pen)
    venv.env_method("set_stand_weights", args.up_w, args.quiet_w)
    if args.angle_language:
        venv.env_method("set_angle_language", True)
    if args.cmd_scale:
        venv.env_method("set_cmd_scale", True)
    lvl_now = None
    cap0, cap1 = (float(x) for x in (args.foot_cap.split(":") * 2)[:2])
    if args.flat_feet:
        venv.env_method("set_flat_feet", args.flat_feet, args.flat_w)
    if args.even_w:
        venv.env_method("set_even_weight", args.even_w)
    if args.exact_share:
        venv.env_method("set_exact_share", args.exact_share)
    if args.step_recovery or args.step_recovery_v2:
        venv.env_method("set_step_recovery", 2.0, 1.0, 2.0, 1.0, args.step_recovery_v2)
    if args.push_calm:
        venv.env_method("set_push_calm", {x.split(":")[0]: tuple(map(float, x.split(":")[1:3]))
                                          for x in args.push_calm.split(",") if x})
    if args.knee_bend:
        venv.env_method("set_knee_bend", args.knee_bend, 0.5)
    ladder = {b: 0.0 for b in args.ladder.split(",") if b}
    venv.env_method("set_ladder", ladder)
    if args.stance:
        venv.env_method("set_stance", json.loads(args.stance))
    real = {b: 0.0 for b in bases}                  # per-robot imperfect data level (success-gated, §5.46)
    venv.env_method("set_reality", real)
    pool_sizes = venv.env_method("__getattribute__", "body_pool", indices=[0])[0]
    print(f"pool {args.pool}: {len(pool_sizes)} bodies of {sorted({m['base'] for m in pool_sizes.values()})}", flush=True)

    actor = OnePolicy(frame_dim=FRAME)
    if not args.fresh:
        sd = torch.load(init / "policy.pt", map_location="cpu")
        old = sd["conv.0.weight"].shape[1]
        if old < FRAME:                             # §5.77/5.78: new inputs start at zero weight -> the same policy
            sd["conv.0.weight"] = torch.cat([sd["conv.0.weight"], torch.zeros(64, FRAME - old, 1)], 1)
            sd["mlp.0.weight"] = torch.cat([sd["mlp.0.weight"], torch.zeros(256, FRAME - old)], 1)
            print(f"policy grown from {old} to {FRAME} inputs per frame (new inputs start at zero weight)", flush=True)
        actor.load_state_dict(sd)
    mean_actor = copy.deepcopy(actor).eval() if args.avg_policy else actor     # §5.116 what is saved and used afterwards
    stand0 = copy.deepcopy(actor).eval()            # §5.88 the starting policy, frozen: how it stood before this run
    if args.stand_from:                             # §5.93 or the standing of another run (same sensor normalisation)
        sd0 = torch.load(Path(args.stand_from) / "policy.pt", map_location="cpu")
        extra = FRAME - sd0["conv.0.weight"].shape[1]
        if extra:
            sd0["conv.0.weight"] = torch.cat([sd0["conv.0.weight"], torch.zeros(64, extra, 1)], 1)
            sd0["mlp.0.weight"] = torch.cat([sd0["mlp.0.weight"], torch.zeros(256, extra)], 1)
        stand0.load_state_dict(sd0)
        print(f"standing guard copies {args.stand_from}", flush=True)
    log_std = nn.Parameter(torch.full((13,), float(np.log(args.std))))
    critic = Critic(HISTORY * FRAME)
    MIR = Mirror(HISTORY * FRAME, FRAME)
    both = lambda a, b: 0.5 * (a + MIR.act(b))          # a = answer for the robot, b = for its mirror image
    NPROP = 9                                           # stand_env.BODY_PROPS
    body_head = nn.Linear(128, NPROP)                   # §5.65 body recognition: history encoder -> body properties
    if args.body_est and (init / "body_head.pt").exists():
        body_head.load_state_dict(torch.load(init / "body_head.pt", map_location="cpu"))
    opt_a = torch.optim.Adam(list(actor.parameters()) + [log_std] + list(body_head.parameters()), lr=args.lr_actor)
    prop_mu, prop_sd = None, None

    def encode(o):                                      # the policy's own history encoder (its "body memory")
        x = o.reshape(o.shape[0], actor.history, actor.frame_dim)
        return actor.enc(actor.conv(x.transpose(1, 2)))
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr_critic)
    priv_stat, ret_stat = RunningStat((CPRIV_DIM,)), RunningStat(())
    beta = {b: args.beta0 for b in bases}
    harness = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in args.harness.split(",") if kv}
    h_max = {b: max(v, 0.7) for b, v in harness.items()} if args.harness_gentle else dict(harness)   # §5.95 it may come back up to 0.7
    walk_ok = {b: collections.deque(maxlen=30) for b in bases}        # §5.97 1 = episode without a fall while stepping / walking
    alone_ok = collections.defaultdict(lambda: collections.deque(maxlen=30))   # §5.110 no-support episodes without a fall
    speed_score = {b: collections.deque(maxlen=20) for b in bases}    # speed reached / asked
    step_score = {b: collections.deque(maxlen=20) for b in bases}     # §5.81 steps made / asked, last episodes
    if args.resume:
        st = torch.load(init / "trainer_state.pt", map_location="cpu", weights_only=False)
        try:
            critic.load_state_dict(st["critic"])
        except RuntimeError:                         # §5.77: input size changed (walking) -> a new critic, warmed up
            print("critic: input size changed - starting a new critic", flush=True)
        log_std.data[:] = st["log_std"] if not args.std_reset else float(np.log(args.std_reset))
        beta.update({b: v for b, v in st["beta"].items() if b in beta})
        priv_stat.mean, priv_stat.var, priv_stat.n = st["priv_stat"]
        # Anything that changes what a state is worth (reward, discount, episode length, robots, stance, penalties,
        # noise, curriculum) makes the old critic wrong; without a warm-up its advantages pushed the first updates to
        # KL 0.26-0.44 (26-44x the target) in ppo_apollo_wide_v1/v2 and fix_v1, which skipped it (§5.51).
        a0 = cfg0.get("args", {})
        changed_v = [k for k, d in VALUE_KEYS.items() if str(a0.get(k, d)) != str(getattr(args, k))]
        if cfg0.get("task", "recover7") != args.task:
            changed_v.insert(0, "task")
        if not changed_v and not args.reset_return_stats:
            ret_stat.mean, ret_stat.var, ret_stat.n = st["ret_stat"]
            args.critic_warmup = 0
        else:   # the critic must re-learn values first (actor frozen for --critic-warmup updates)
            print(f"settings changed vs {init.name} ({', '.join(changed_v) or '--reset-return-stats'}): return stats "
                  f"reset, critic warm-up {args.critic_warmup} updates", flush=True)
        if not args.harness and st.get("harness"):
            harness = dict(st["harness"]); h_max = dict(st.get("harness_max", harness))
        if st.get("real"):
            real.update({b: v for b, v in st["real"].items() if b in real})
            venv.env_method("set_reality", real)
        if st.get("ladder"):
            ladder.update({b: v for b, v in st["ladder"].items() if b in ladder})
            venv.env_method("set_ladder", ladder)
        venv.env_method("set_beta", beta)
        print(f"resumed {init}: noise {log_std.exp().mean():.3f}, difficulty {beta}", flush=True)
    venv.env_method("set_harness", harness)
    if harness:
        print(f"harness (training aid, fades out): {harness}", flush=True)
    pnorm = lambda p: torch.as_tensor(np.clip((p - priv_stat.mean) / np.sqrt(priv_stat.var + 1e-6), -10, 10),
                                      dtype=torch.float32)

    gamma, lam, T = args.gamma, 0.95, args.rollout
    obs = venv.reset()
    cpriv = np.array([ri["cpriv"] for ri in venv.reset_infos])
    props = np.array([ri["props"] for ri in venv.reset_infos], np.float32)
    priv_stat.update(cpriv)
    ret_run = np.zeros(E)
    outcomes = {b: collections.deque(maxlen=30) for b in bases}
    recent = collections.deque(maxlen=400)       # (base, seconds survived, survived?)
    behaviour = collections.defaultdict(list)     # base -> episode behaviour summaries since the last print
    cur_len, steps, upd, t0 = np.zeros(E), 0, 0, time.time()
    best = -1.0
    free = collections.deque(maxlen=40)

    nz = {kv.split(':')[0]: float(kv.split(':')[1]) for kv in args.noise_scale.split(',') if kv}
    env_scale = np.ones(E, np.float32)            # exploration noise multiplier of each env's current robot
    push_now, walk_now = None, None
    while steps < args.steps:
        if args.walk:                                             # §5.77: commands grow as training goes
            w0, w1 = (float(x) for x in args.walk_ramp.split(":"))
            ws = round(w0 + (w1 - w0) * min(1.0, steps / max(args.walk_ramp_steps, 1)), 3)
            if ws != walk_now:
                venv.env_method("set_walk_range", ws)
                walk_now = ws
        if args.push_speed_ramp:                                  # §5.74: shoves get stronger as training goes
            p0, p1 = (float(x) for x in args.push_speed_ramp.split(":"))
            ps = round(p0 + (p1 - p0) * min(1.0, steps / max(args.push_ramp_steps, 1)), 2)
            if ps != push_now:
                venv.env_method("set_push", args.push_prob, ps)
                push_now = ps
        if args.foot_level:                                       # §5.59: foot levelling, its cap ramped (all robots)
            cap = round(cap0 + (cap1 - cap0) * min(1.0, steps / max(args.foot_cap_ramp, 1)), 3)
            if cap != lvl_now:
                venv.env_method("set_foot_level", args.foot_level, cap, args.foot_level_roll)
                lvl_now = cap
        B_obs = np.zeros((T, E, obs.shape[1]), np.float32)
        B_priv = np.zeros((T, E, CPRIV_DIM), np.float32)
        B_act = np.zeros((T, E, 13), np.float32)
        B_mu = np.zeros((T, E, 13), np.float32)
        B_logp, B_val, B_rew, B_done = (np.zeros((T, E), np.float32) for _ in range(4))
        B_sc = np.ones((T, E), np.float32)
        B_prop = np.zeros((T, E, NPROP), np.float32)
        raw_rew = []
        t_noise = None
        for t in range(T):
            with torch.no_grad():
                on = nrm(obs)
                mu = both(actor(on), actor(nrm(mirror_obs_np(obs, args.angle_language, FRAME)))) if args.both_sides else actor(on)
                sc = torch.tensor(env_scale)[:, None]
                std = log_std.exp() * sc
                eps = torch.randn_like(mu)
                if args.noise_hold:                     # still a standard normal at every tick, so the policy's probabilities stay right
                    slow = eps.clone() if t_noise is None else args.noise_hold * t_noise + (1 - args.noise_hold ** 2) ** 0.5 * torch.randn_like(mu)
                    t_noise, eps = slow, 0.5 ** 0.5 * (eps + slow) if t_noise is not None else eps
                a = mu + std * eps
                logp = (-0.5 * ((a - mu) / std) ** 2 - torch.log(std) - 0.5 * np.log(2 * np.pi)).sum(1)
                v = critic(on, pnorm(cpriv))
            B_sc[t] = env_scale
            B_prop[t] = props
            B_mu[t] = mu.numpy()
            B_obs[t], B_priv[t], B_act[t], B_logp[t], B_val[t] = obs, cpriv, a.numpy(), logp.numpy(), v.numpy()
            obs2, r, dones, infos = venv.step(np.clip(a.numpy(), -limit, limit))
            raw_rew.append(r.mean())
            ret_run = ret_run * gamma + r
            ret_stat.update(ret_run)
            r = r / np.sqrt(ret_stat.var + 1e-8)
            cur_len += 1
            for i, dn in enumerate(dones):
                if not dn:
                    continue
                inf = infos[i]
                if inf.get("TimeLimit.truncated"):      # time limit, not a fall: bootstrap from the last state
                    with torch.no_grad():
                        tv = critic(nrm(inf["terminal_observation"][None]), pnorm(cpriv[i:i + 1]))
                    r[i] += gamma * float(tv)
                secs = cur_len[i] * 0.02
                surv = secs / args.episode_s
                base = inf.get("base", "?")
                helped = harness.get(base, 0.0) > 0 and inf.get("alone")     # §5.110 the support follows only the episodes that had it
                if inf.get("alone"):
                    alone_ok[base].append(float(not inf["fell"]))
                if helped:
                    base = "?"
                if base in step_score and inf.get("step_score") is not None:
                    step_score[base].append(inf["step_score"])
                if base in walk_ok and inf.get("walk_ok") is not None and not (inf["fell"] and inf["since_push"] * 0.02 < 3.0):   # §5.107 a fall from a shove does not bring the support back
                    walk_ok[base].append(inf["walk_ok"])
                if base in speed_score and inf.get("speed_score") is not None:
                    speed_score[base].append(inf["speed_score"])
                if base in outcomes:
                    outcomes[base].append(surv)
                    if base == args.until_stands and harness.get(base, 0.0) == 0.0 and ladder.get(base, 1.0) >= 1.0:
                        free.append(surv > 0.999)           # no-harness episodes of the --until-stands robot
                base = inf.get("base", "?")
                recent.append((base, secs, not inf.get("fell", False)))
                if "behaviour" in inf:
                    behaviour[base].append(inf["behaviour"])
                cur_len[i], ret_run[i] = 0, 0.0
                cpriv[i] = venv.reset_infos[i]["cpriv"]
                props[i] = venv.reset_infos[i]["props"]
            B_rew[t], B_done[t] = r, dones
            obs = obs2
            for i, inf in enumerate(infos):
                env_scale[i] = nz.get(inf.get("base", ""), 1.0) if not dones[i] else 1.0
                if not dones[i] and args.shove_explore != 1.0 and inf.get("since_push", 1e9) * 0.02 < 1.5:
                    env_scale[i] *= args.shove_explore      # §5.75: try bigger moves (steps) right after a shove
                if not dones[i]:
                    cpriv[i, :8] = inf["priv"]      # hidden body params may change mid-episode
                    props[i] = inf["props"]
            steps += E
        priv_stat.update(B_priv.reshape(-1, CPRIV_DIM))

        # GAE
        with torch.no_grad():
            last_v = critic(nrm(obs), pnorm(cpriv)).numpy()
        adv = np.zeros((T, E), np.float32)
        gae = np.zeros(E, np.float32)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else B_val[t + 1]
            nonterm = 1.0 - B_done[t]
            delta = B_rew[t] + gamma * nv * nonterm - B_val[t]
            gae = delta + gamma * lam * nonterm * gae
            adv[t] = gae
        ret = adv + B_val

        O = nrm(B_obs.reshape(T * E, -1))
        OM = nrm(mirror_obs_np(B_obs.reshape(T * E, -1), args.angle_language, FRAME)) if args.mirror_w or args.both_sides else None
        P = pnorm(B_priv.reshape(T * E, -1))
        A = torch.tensor(B_act.reshape(T * E, -1))
        if args.stand_keep:                             # frames told to stand still: command (3) + clock (2) are all zero (frame 0 = the newest)
            STILL = torch.tensor((np.abs(B_obs.reshape(T * E, HISTORY, FRAME)[:, 0, 75:]).max(1) < 1e-6).astype(np.float32))
            with torch.no_grad():
                A0 = torch.cat([both(stand0(O[i:i + 4096]), stand0(OM[i:i + 4096])) if args.both_sides else stand0(O[i:i + 4096]) for i in range(0, T * E, 4096)])
        if args.smooth_w:                               # §5.116 the middle of the answers one tick before and after, same episode only
            MID, MOK = B_mu.copy(), np.zeros((T, E), np.float32)
            MID[1:-1] = 0.5 * (B_mu[:-2] + B_mu[2:])
            MOK[1:-1] = (1.0 - B_done[:-2]) * (1.0 - B_done[1:-1])
            MID, MOK = torch.tensor(MID.reshape(T * E, 13)), torch.tensor(MOK.reshape(-1))
        LP = torch.tensor(B_logp.reshape(-1))
        SC = torch.tensor(B_sc.reshape(-1, 1))
        ADV = torch.tensor(adv.reshape(-1))
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        RET = torch.tensor(ret.reshape(-1))
        PR = B_prop.reshape(T * E, NPROP)
        if args.body_est and prop_mu is None:           # targets are logs: centre from the first rollout, fixed scale
            prop_mu, prop_sd = np.nanmean(PR, 0), np.full(NPROP, 0.7, np.float32)   # 0.7 in log = a factor of 2
        PRn = torch.tensor(np.nan_to_num((PR - prop_mu) / prop_sd, nan=0.0)) if args.body_est else None
        PRm = torch.tensor(np.isfinite(PR).astype(np.float32)) if args.body_est else None
        train_actor = upd >= args.critic_warmup
        bes = []
        kls, vls, syms, keeps, jerks = [], [], [], [], []
        stop = False
        for _ in range(args.epochs):
            perm = torch.randperm(T * E)
            for s in range(0, T * E, args.minibatch):
                idx = perm[s:s + args.minibatch]
                vl = ((critic(O[idx], P[idx]) - RET[idx]) ** 2).mean()
                opt_c.zero_grad(); vl.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 1.0); opt_c.step()
                vls.append(vl.item())
                if train_actor and not stop:
                    mu = one = actor(O[idx])
                    if args.mirror_w or args.both_sides:
                        other = actor(OM[idx])
                    if args.both_sides:
                        mu = both(one, other)
                    sd = log_std.exp() * SC[idx]
                    lp = (-0.5 * ((A[idx] - mu) / sd) ** 2 - torch.log(sd) - 0.5 * np.log(2 * np.pi)).sum(1)
                    ratio = (lp - LP[idx]).exp()
                    pl = -torch.min(ratio * ADV[idx], ratio.clamp(0.8, 1.2) * ADV[idx]).mean()
                    if args.body_est:               # §5.65 body recognition loss (missing joints masked out)
                        be = (((body_head(encode(O[idx])) - PRn[idx]) ** 2) * PRm[idx]).sum() / PRm[idx].sum()
                        pl = pl + args.body_est * be
                        bes.append(be.item())
                    if args.mirror_w:
                        sym = ((other - MIR.act(one)) ** 2).mean()
                        pl = pl + args.mirror_w * sym
                        syms.append(sym.item())
                    if args.stand_keep:
                        keep = (((mu - A0[idx]) ** 2).mean(1) * STILL[idx]).sum() / (STILL[idx].sum() + 1e-6)
                        pl = pl + args.stand_keep * keep
                        keeps.append(keep.item())
                    if args.smooth_w:
                        jerk = (((mu - MID[idx]) ** 2).mean(1) * MOK[idx]).sum() / (MOK[idx].sum() + 1e-6)
                        pl = pl + args.smooth_w * jerk
                        jerks.append(jerk.item())
                    opt_a.zero_grad(); pl.backward()
                    nn.utils.clip_grad_norm_(list(actor.parameters()) + [log_std], 1.0); opt_a.step()
                    with torch.no_grad():
                        log_std.clamp_(float(np.log(0.05)), float(np.log(0.6)))
                        kl = ((ratio - 1) - (lp - LP[idx])).mean().item()
                    kls.append(kl)
                    if kl > 1.5 * args.target_kl:
                        stop = True
        upd += 1
        if args.avg_policy and train_actor:
            with torch.no_grad():
                for a, b in zip(mean_actor.parameters(), actor.parameters()):
                    a.lerp_(b, 1.0 - args.avg_policy)

        # performance-based curriculum, per training robot
        changed = []
        for b in bases:
            o = outcomes[b]
            if b in ladder and ladder[b] < 1.0 and len(o) >= 20:     # ladder first: pushes, bad starts, randomization
                m = float(np.mean(o))
                if m > 0.6:
                    ladder[b] = round(min(1.0, ladder[b] + 0.1), 2); o.clear(); changed.append(f"{b} ladder {ladder[b]:.1f}")
                elif m < 0.3 and ladder[b] > 0.0:
                    ladder[b] = round(max(0.0, ladder[b] - 0.1), 2); o.clear(); changed.append(f"{b} ladder {ladder[b]:.1f}")
                venv.env_method("set_ladder", ladder)
                continue
            if args.harness_gentle and h_max.get(b, 0.0) > 0:   # §5.95 (before, a harness at 0 could never come back)
                o = walk_ok[b] if args.walk_table else o            # §5.96 falls while standing kept the harness up
                goes = not args.walk_table or (len(speed_score[b]) >= 10 and np.mean(speed_score[b]) > 0.5)
                m, small, new_h = float(np.mean(o)) if o else 1.0, harness[b] <= 0.3, harness[b]
                if len(o) >= 20 and m > 0.8 and goes and len(step_score[b]) >= 10 and np.mean(step_score[b]) > 0.6:
                    new_h = round(max(0.0, harness[b] - (0.05 if small else args.harness_step)), 3)
                elif (len(o) >= 12 and m < 0.6) or (args.walk_table and (      # §5.103 or it stopped stepping / going (h1 stood waiting)
                        (len(step_score[b]) >= 10 and np.mean(step_score[b]) < 0.5)
                        or (len(speed_score[b]) >= 10 and np.mean(speed_score[b]) < 0.25))):
                    new_h = round(min(h_max[b], harness[b] + (0.05 if small else args.harness_step / 2)), 3)
                if new_h != harness[b]:
                    harness[b] = new_h
                    step_score[b].clear(); speed_score[b].clear(); o.clear(); changed.append(f"{b} harness {new_h:.2f}")
                    venv.env_method("set_harness", harness)
                    continue
                o = outcomes[b]
                if harness[b] > 0:
                    continue                                    # shoves / data flaws only get harder without a harness
            if len(o) >= 20 and harness.get(b, 0.0) > 0:      # harnessed: fade the harness, keep difficulty
                m = float(np.mean(o))
                # §5.81 stepping stage: support only fades once the robot really steps (standing still is not enough)
                stepped = not args.step_only or (len(step_score[b]) >= 10 and np.mean(step_score[b]) > 0.6)
                if m > 0.8 and stepped:
                    step_score[b].clear()
                    harness[b] = round(max(0.0, harness[b] - args.harness_step), 3); o.clear(); changed.append(f"{b} harness {harness[b]:.2f}")
                elif m < 0.4 and harness[b] < h_max[b]:
                    harness[b] = round(min(h_max[b], harness[b] + args.harness_step / 2), 3); o.clear(); changed.append(f"{b} harness {harness[b]:.2f}")
                if harness[b] == 0.0:
                    o.clear()
                venv.env_method("set_harness", harness)
            elif len(o) >= 20:
                # success raises whichever is behind (shoves = beta, imperfect data = real), failure lowers whichever
                # is ahead, so a robot only gets more flaws / harder shoves once it stands with what it has (§5.46)
                m = float(np.mean(o))
                rr = real[b] / args.reality if args.reality > 0 else 1.0
                if m > 0.8 and (beta[b] < 1.0 or rr < 1.0):
                    if rr < beta[b] or beta[b] >= 1.0:
                        real[b] = round(min(args.reality, real[b] + 0.1 * args.reality), 3); changed.append(f"{b} data+")
                    else:
                        beta[b] = round(min(1.0, beta[b] + 0.1), 2); changed.append(f"{b}+")
                    o.clear()
                elif m < 0.4 and (beta[b] > 0.0 or real[b] > 0.0):
                    if real[b] > 0.0 and (rr >= beta[b] or beta[b] <= 0.0):
                        real[b] = round(max(0.0, real[b] - 0.1 * args.reality), 3); changed.append(f"{b} data-")
                    else:
                        beta[b] = round(max(0.0, beta[b] - 0.1), 2); changed.append(f"{b}-")
                    o.clear()
        if changed:
            venv.env_method("set_beta", beta)
            venv.env_method("set_reality", real)

        # need-based sampling: share of STEPS per robot ~ how far it is from surviving the whole episode
        # (floor --min-share so stood robots aren't forgotten); episodes are picked ~ share / mean episode length,
        # because a robot that falls in 2 s needs many more episodes to get the same number of steps
        if args.need_sampling:
            lens = collections.defaultdict(list)
            for b2, s2, _ in recent:
                lens[b2].append(s2)
            need = {b: max(args.min_share, 1.0 - np.mean(lens[b]) / args.episode_s) if lens[b] else 1.0 for b in bases}
            need.update({b: 1.0 for b in bases if harness.get(b, 0.0) > 0})   # still learning with support
            tot = sum(need.values())
            share = {b: need[b] / tot for b in bases}
            focus = set(filter(None, args.focus.split(",")))
            cap = {b: (args.focus_share if b in focus and args.focus_share is not None else args.max_share) for b in bases}
            for _ in range(5):                       # cap (e.g. Apollo), give the rest to the others
                over = {b: v for b, v in share.items() if v > cap[b] + 1e-9}
                if not over:
                    break
                extra = sum(v - cap[b] for b, v in over.items())
                under = [b for b in bases if b not in over]
                ut = sum(share[b] for b in under)
                share = {b: cap[b] if b in over else share[b] + extra * share[b] / ut for b in bases}
            if args.share_floor:                     # §5.73: no robot is starved because it already stands
                low = {b for b in bases if b != "proc" and share[b] < args.share_floor}
                if low:
                    rest = [b for b in bases if b not in low]
                    left = 1.0 - args.share_floor * len(low)
                    rt = sum(share[b] for b in rest)
                    share = {b: args.share_floor if b in low else share[b] * left / rt for b in bases}
            ep_w = {b: share[b] / max(np.mean(lens[b]) if lens[b] else args.episode_s, 0.5) for b in bases}
            venv.env_method("set_base_weights", ep_w)

        sps = steps / (time.time() - t0)
        eps = list(recent)
        mean_s = np.mean([e[1] for e in eps]) if eps else 0.0
        surv = np.mean([e[2] for e in eps]) if eps else 0.0
        print(f"[upd {upd:4d} | {steps:>10,} steps | {sps:,.0f}/s] episode {mean_s:5.1f}s of {args.episode_s:.0f}  "
              f"full {surv:4.0%}  reward/step {np.mean(raw_rew):5.2f}  std {log_std.exp().mean():.3f}  "
              f"vloss {np.mean(vls):.3f}  kl {np.mean(kls) if kls else 0:.4f}  "
              + (f"sym {np.mean(syms):.4f}  " if syms else "")
              + (f"keep {np.mean(keeps):.4f}  " if keeps else "")
              + (f"jerk {np.mean(jerks):.4f}  " if jerks else "")
              + (f"body-est {np.mean(bes):.3f}  " if bes else "")
              + f"{'policy+critic' if train_actor else 'critic warm-up'}"
              f"{'  curriculum ' + ' '.join(changed) if changed else ''}", flush=True)
        if upd % 10 == 0:
            per = collections.defaultdict(list)
            for b, s, _ in eps:
                per[b].append(s)
            if args.alone:
                print("    no support, from standing, no fall: " + "  ".join(f"{b} {np.mean(alone_ok[b]):.0%}" for b in bases if alone_ok[b]), flush=True)
            print("    per robot (s survived | difficulty" + (" | data share" if args.need_sampling else "") + "): " + "  ".join(
                f"{b} {np.mean(per[b]) if per[b] else float('nan'):4.1f}|{beta[b]:.1f}"
                + (f"|{share[b]:.0%}" if args.need_sampling else "")
                + (f"|harness {harness[b]:.2f}" if b in harness else "")
                + (f"|steps {np.mean(step_score[b]):.0%}" if step_score[b] else "")
                + (f"|speed {np.mean(speed_score[b]):.0%}" if speed_score[b] else "") + (f"|no fall {np.mean(walk_ok[b]):.0%}" if walk_ok[b] else "")
                + (f"|ladder {ladder[b]:.1f}" if b in ladder else "")
                + (f"|data {real[b]:.1f}" if args.reality > 0 else "") for b in bases), flush=True)
            for b in bases:
                bl = behaviour.pop(b, [])
                if not bl:
                    continue
                good = [x for x in bl if not x["fell"]]
                bad = [x for x in bl if x["fell"]]
                print(f"      {b:9s} {len(bl):3d} episodes: GOOD (stood {args.episode_s:.0f} s) {len(good)}, BAD (fell) {len(bad)}",
                      flush=True)
                avg = lambda xs, k, dflt=np.nan: np.mean([x.get(k, dflt) for x in xs])
                for tag, xs in (("GOOD", good), ("BAD ", bad)):
                    if not xs:
                        continue
                    extra = ""
                    if tag.strip() == "BAD":
                        cnt = lambda f: ", ".join(f"{k} {v}" for k, v in collections.Counter(f(x) for x in xs).most_common())
                        extra = (f" | falls: {cnt(lambda x: x['fell'])} | when: "
                                 f"{cnt(lambda x: 'early' if x['secs'] < 3 else 'mid' if x['secs'] < 15 else 'late')} | "
                                 f"after push {sum(x.get('after_push', False) for x in xs)} | first foot up: "
                                 f"{cnt(lambda x: x.get('first_lift') or 'none')}")
                    print(f"        {tag} feet width {avg(xs, 'width_cm'):+5.1f} cm, slide {avg(xs, 'slide_cm'):5.0f} cm, "
                          f"drift {avg(xs, 'drift_cm'):4.0f} cm, turn {avg(xs, 'turn_deg'):3.0f} deg, max tilt {avg(xs, 'max_tilt'):3.0f} deg, "
                          f"one foot {avg(xs, 'one_foot'):4.0%}, steps {avg(xs, 'steps_10s'):4.1f}/10s, jitter {avg(xs, 'jitter'):.3f}, "
                          f"d {avg(xs, 'd'):.2f}, bad start {sum(x.get('bad_start', False) for x in xs)}{extra}", flush=True)
            torch.save(mean_actor.state_dict(), out / "policy.pt")
            torch.save(body_head.state_dict(), out / "body_head.pt")
            if args.ckpt_every and steps // args.ckpt_every > getattr(main, "_last_ckpt", 0):
                main._last_ckpt = steps // args.ckpt_every             # §5.73: a copy to test while training runs
                ck = out / f"ckpt_{main._last_ckpt * args.ckpt_every:08d}"
                ck.mkdir(exist_ok=True)
                for fn in ("policy.pt", "config.json", "hist_norm.npz", "trainer_state.pt", "body_head.pt"):
                    shutil.copyfile(out / fn, ck / fn)
            torch.save({"critic": critic.state_dict(), "log_std": log_std.data, "beta": beta, "steps": steps,
                        "priv_stat": (priv_stat.mean, priv_stat.var, priv_stat.n),
                        "ret_stat": (ret_stat.mean, ret_stat.var, ret_stat.n),
                        "harness": harness, "harness_max": h_max, "ladder": ladder, "real": real}, out / "trainer_state.pt")
            if args.until_stands and len(free) == free.maxlen and np.mean(free) >= 0.8:
                print(f"{args.until_stands} stands with no harness: {np.mean(free):.0%} of its last {len(free)} episodes "
                      f"stood 40 s - stopping", flush=True)
                break
    torch.save(mean_actor.state_dict(), out / "policy.pt")
    torch.save(body_head.state_dict(), out / "body_head.pt")
    if args.ckpt_every:                                     # the final policy is a checkpoint too (tested like the others)
        ck = out / f"ckpt_{args.steps:08d}"
        ck.mkdir(exist_ok=True)
        for fn in ("policy.pt", "config.json", "hist_norm.npz", "trainer_state.pt", "body_head.pt"):
            shutil.copyfile(out / fn, ck / fn)
    (out / "DONE").write_text("done\n")      # tells watch_training.py to stop
    print("done", flush=True)


if __name__ == "__main__":
    main()
