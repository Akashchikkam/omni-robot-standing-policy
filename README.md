# omni-robot-standing-policy

> **⚠️ Work in progress, simulation only (MuJoCo).** Nothing here has been tested on a real robot. Results change from
> run to run; numbers below are from the runs named next to them.

**Project page:** https://akashchikkam.github.io/omni-robot-standing-policy/ · **Paper (PDF):** [docs/paper/paper_preview.pdf](docs/paper/paper_preview.pdf)

**Goal:** ONE neural-network policy, with no robot ID, that makes *any* two-legged humanoid stand, recover from shoves
and later walk. Every robot is treated by the same rules; there are no per-robot fixes.

| Branch | What it holds |
|---|---|
| [`main`](https://github.com/Akashchikkam/omni-robot-standing-policy/tree/main) | the **old method** (offsets from each robot's own stand pose, teacher → student → mode switch), unchanged |
| [`new-method-angle-language`](https://github.com/Akashchikkam/omni-robot-standing-policy/tree/new-method-angle-language) | **this page: the new method** (one angle language, generated bodies, fair training), plus walking work |

## Update (2026-12-30): walks forward, backward, left and right

![Seven humanoids walking forward, backward, left and right under the same policy in MuJoCo](docs/images/walking_4_directions.png)

*Same policy on all 7 robots, one walk per robot and direction, from the simulation. Faint = start, solid = where the robot is after 5 s (forward) or
10 s (the others). Forward and backward are seen from the side, left and right from behind.*

Simulation only, flat floor, no support, no shoves: 5 starts of 8 s per direction. The numbers are the share of the asked speed that was reached;
**bold** = passed (stayed up, really stepped, at least half of the asked speed). No robot fell in these 210 walks (turning included).

| Robot | Forward | Backward | Left | Right |
|---|---|---|---|---|
| Unitree H2 | **71 %** | **69 %** | 37 % | 21 % |
| Unitree H1-2 | **76 %** | **69 %** | 42 % | 32 % |
| Unitree G1 | **86 %** | **81 %** | 45 % | 36 % |
| Asimov 1 | **94 %** | **93 %** | **71 %** | **71 %** |
| Fourier N1 | **89 %** | **66 %** | **58 %** | 49 % |
| Unitree R1 (never trained on) | **95 %** | **73 %** | 46 % | 41 % |
| Booster T1 (never trained on) | **67 %** | **111 %** | 46 % | 41 % |

One policy for all: `runs/ppo_walk_v17`. The asked speeds are slow: about 0.25-0.3 m/s forward, half of that backward, 0.1-0.13 m/s sideways.
Still open: sideways is slow and most robots turn while doing it (N1 most, about 110 degrees in 16 s), turning comes only from the built-in step pattern (still at 50 %), the feet slide part of the way, and shoves of
0.5 m/s knock some robots over (G1 stayed up in 4 of 16, R1 in 2 of 16). Details: `TRAINING_LOG.md` §5.113-5.118.

## Update (2026-12-27): less formula, first backward steps, shoves while walking

The built-in step pattern now moves the legs only half as much as before; the policy does the rest. No support, 5 starts per speed, 16 shoves per strength.

| Robot | Forward 0.05 | Forward 0.1 | Backward 0.025 | Backward 0.05 | Shove 0.3 m/s | Shove 0.5 m/s |
|---|---|---|---|---|---|---|
| Unitree H2 | 5/5 | 0/5 (too slow) | 5/5 | 4/5 | 15/16 | 10/16 |
| Unitree H1-2 | 5/5 | 5/5 | 0/5 | 0/5 | 16/16 | 10/16 |
| Unitree G1 | 5/5 | 5/5 | 0/5 | 0/5 | 11/16 | 1/16 |
| Asimov 1 | 5/5 | 5/5 | 4/5 | 5/5 | 15/16 | 6/16 |
| Fourier N1 | 5/5 | 5/5 | 0/5 | 0/5 | 15/16 | 8/16 |
| Unitree R1 (never trained on) | 5/5 | 5/5 | 0/5 | 0/5 | 13/16 | 0/16 |
| Booster T1 (never trained on) | 5/5 | 5/5 | 0/5 | 0/5 | 16/16 | 10/16 |

Forward and shoves: `runs/ppo_walk_v10`. Backward: `runs/ppo_walk_v11`, a different policy. The 0/5 backward robots mostly stay up but move
back too slowly. Shoves of 1 m/s knock over all 7, and the robots do not walk straight yet. Details: `TRAINING_LOG.md` §5.106–5.112.

## Newest result (2026-12-26): one policy walks 7 humanoids

[![Play the video: eight humanoids walking under the same policy in MuJoCo](docs/images/walking_video.jpg)](https://akashchikkam.github.io/omni-robot-standing-policy/#walking)

*Click to play the video (screen recording of the MuJoCo viewer, about 3.5x slower than real time). One policy, no robot ID. Left to right: Unitree H2, H1-2, H1 and G1, Asimov 1, Fourier N1, Unitree R1, Booster T1. H1 steps too, but too slowly to pass the walking test, so it is not one of the 7.*

`runs/ppo_walk_v6_best` (the 8 M step checkpoint of walk v6). Test: 5 starts per robot, 8 s, no support. "Passed" = no
fall, more than 60 % of the asked steps made and at least half of the asked distance covered. Speeds are in body units
(0.1 ≈ 0.25–0.3 m/s asked, depending on leg length).

![Walking tests passed per robot](docs/images/walking_per_robot.png)

| Robot | In training? | Passed at 0.05 | Passed at 0.1 | Distance in 8 s at 0.1 |
|---|---|---|---|---|
| Unitree H2 | yes | 5/5 | 5/5 | 1.72 m |
| Fourier N1 | yes | 5/5 | 5/5 | 1.72 m |
| Unitree R1 | **never** | 5/5 | 5/5 | 1.68 m |
| Unitree G1 | yes | 5/5 | 5/5 | 1.67 m |
| Asimov 1 | yes | 5/5 | 5/5 | 1.51 m |
| Unitree H1-2 | yes | 5/5 | 5/5 | 1.51 m |
| Booster T1 | **never** | 5/5 | 5/5 | 1.24 m |
| Berkeley Humanoid | no, but used to choose the setup rules | 4/5 | 2/5 | 0.95 m |
| ToddlerBot | **never** | 0/5 | 5/5 | 0.75 m |
| Unitree H1 | yes | 0/5 (too slow) | 0/5 (too slow) | 1.09 m |
| Robotis OP3 | **never** | 0/5 (mostly waits) | 0/5 (mostly waits) | 0.32 m |
| Apptronik Apollo, PNDbotics Adam Lite | yes | 0/5 | 0/5 | falls |
| PAL TALOS | **never** | 0/5 | 0/5 | falls after 2–3 s |

**How it walks.** A built-in step pattern, the same formula for every robot in body units, moves the legs; the policy
adds its corrections on top and keeps the balance. With the policy switched off, the 7 walking robots and the Berkeley Humanoid all fall
within 1.2–2.6 s. In training a support harness holds the robot and fades out as it succeeds. It comes back when a robot
falls, but also when it stops stepping or moving. Three setup rules (least motor stiffness, stance width, weight-shift
limit) are the same for all robots.

**Honest limits.** Simulation only. The steps are quick and short (2–2.6 per second, 4–10 cm each), the real speed is
0.1–0.2 m/s, and the robots drift sideways. The 8 M checkpoint was picked using 3 of these same 5 starts, and it is
better than the end of the run at 10 M. Shove recovery is still not solved.

Watch it:
```bash
.venv/bin/mjpython scripts/play_steps.py runs/ppo_walk_v6_best h2,h1_2,g1fast,asimov,n1,r1,t1,berkeley --speed 0.1 --front
```

## New method (2026-12-08 → 2026-12-18): what we built

![The new method in one picture: 4 ideas, one policy, results](docs/images/new_method_overview.png)

**1. One "angle language" for every robot.** The policy sees each joint as an *absolute* angle on one shared scale
(180° = straight leg, the same sign on every robot) instead of an offset from that robot's own pose. A bent knee means
the same number on a 50 cm robot and on a 1.8 m robot.

**2. One rule for the stand pose.** Each robot's ideal stand pose is *computed* from its own model by the same rule:
knee bent 17°, pelvis level, soles flat, body's centre of mass over the feet. Plus a built-in ankle levelling (like a
real robot's ankle controller) that keeps the soles flat on the floor.

**3. Bodies generated from one body formula, not hand-picked robots.** We measured 11 real humanoids (mass share of
each body part, leg proportions, foot size, motor strength per body weight) and generated **179,540 training bodies**:
312 masses (3.2–81 kg) × 111 heights (51–183 cm) × 5 payloads (0–2 kg), human-like proportions, plus top-heavy versions
and exact copies of the real robots.

![Generated training bodies, 51 cm to 183 cm](docs/images/generated_bodies.png)

**4. Fair training, so fixing one robot doesn't break another.** Every real robot gets at least 8 % of the training
time and 30 % of its episodes on its exact model; every 0.5 M steps a checkpoint is tested on all 11 robots and only
kept if it is at least as good as the best so far (no-regression rule). Plus a left/right symmetry loss and a small
"which body am I" head.

**5. Test robots kept out of training.** Unitree R1, Booster T1 and Robotis OP3 were never trained on.

> **Correction (found 2026-12-22):** a unit mix-up left the legs of the *generated* bodies almost locked (knee range
> 0–2.4° instead of 0–136°) in every run before `ppo_step_v3`, including `ppo_grid_v6`. It is fixed when a body is loaded.
> The tests on the real robots never used those bodies, so the numbers below stand. With free knees, `ppo_grid_v6_best`
> still stands on 39 of 40 random generated bodies. The paper PDF does not include this correction or the walking yet.

## Results so far

![Standing test per robot](docs/images/standing_per_robot.png)

![Best result per phase](docs/images/results_by_phase.png)

* **Standing still: solved on all 11 robots** (`runs/ppo_grid_v6_best`, 52/55 starts), including the 3 robots it never
  saw, from 50 cm (OP3) to 1.8 m (H2).
* **Shoves: not solved** (`runs/ppo_shove_v1_best`, 42/176). Small shoves (0.3 m/s) are mostly recovered; bigger ones
  are not, because the policy leans and pushes with its ankles but never takes a recovery step. Three runs with
  stepping rewards (shove_v1–v3) did not teach it to step.
* **Walking: learned on 7 robots since 2026-12-26** (see the top of this page). The first tries failed: we added a walking command (forward, sideways, turn speeds in body units, the same
  scale for every robot) and a step rhythm clock.
  * `ppo_walk_v1` (5 M steps) and `ppo_walk_v2` (1 M): standing kept, **0/44 walking commands followed**. A reward
    breakdown (`scripts/diag/walk_reward_breakdown.py`) showed why: standing still earned *more* reward under a walk
    command (+2.7 per step) than trying to walk.
  * `ppo_step_v1` (1 M, stepping in place only): **0 of 8 robots step.** Random exploration never makes a coordinated
    leg lift, so the lift reward was never found, and H1/H2 standing got worse.
  * **What came next:** a stepping reward that guides the swing leg (knee and hip follow a smooth bend curve in the common angle
    language), charges a swing foot that still carries weight, and a support harness that fades out. The built-in step
    pattern was the change that made robots step (`TRAINING_LOG.md` §5.84 onward).

**Training speed note:** on a fanless M1 MacBook Air, speed drops from ~2,400 to ~1,350 steps/s after ~2 minutes
(the chip heats up and slows down), and to ~500 steps/s while checkpoint tests run alongside training.

## Which file does what (new method)

| File | What it does |
|---|---|
| `stand_env.py` | the environment: observations, actions, rewards, shoves, walking commands, body pool, ideal stand pose |
| `robots.py` | the 11 real robots and the shared joint mapping (signs, missing joints); `OMNI_TRAIN_ON` picks extra training robots |
| `ppo_direct.py` | the PPO trainer of the new method: fair sampling, checkpoints, symmetry loss, harness, walking options |
| `one_student.py`, `policy.py` | the one-policy network (history encoder + MLP) and loading any run as obs → action |
| `mirror.py` | left/right mirroring used by the symmetry loss |
| `measure_segments.py`, `measure_factors.py` | measure the real robots → `measure_factors.json` |
| `proc_bodies_grid.py`, `build_pool.py` | generate the training bodies into `bodies/` (not in git; rebuild locally) |
| `check_robots.py` | standing test on all 11 robots |
| `play.py` | watch a policy in the MuJoCo viewer (run with `mjpython`) |
| `scripts/play_steps.py` | watch several robots walk side by side, no support |
| `make_images.py` | the pictures on this page |
| `scripts/train_*.sh` | one script per training run, with its exact settings |
| `scripts/diag/` | tests and diagnostics: `shove_check`, `walk_check`, `walk_reward_breakdown`, `eval_ckpts`, … |
| `runs/<name>/` | trained policies: `config.json`, `policy.pt`, `hist_norm.npz`, test results (`check.txt`, `shoves.txt`, `walk.txt`) |
| `TRAINING_LOG.md` | the full history: every run, result and lesson |

Everything else in the top folder belongs to the old method (see below) and is kept as it was.

## Quick start (new method)

All commands run from the repo folder. See **Dependencies** below for the robot model folders.

Watch the best standing policy on a robot it never trained on:
```bash
.venv/bin/mjpython play.py runs/ppo_grid_v6_best --robot t1
```

Standing test on all 11 robots (~1 min):
```bash
.venv/bin/python check_robots.py runs/ppo_grid_v6_best --starts=3
```

Shove test (16 shoves per robot):
```bash
.venv/bin/python scripts/diag/shove_check.py runs/ppo_shove_v1_best
```

Train (example: the stepping run):
```bash
./scripts/train_step_v1.sh
```

---

# Old method and earlier milestones (unchanged history below)


Train one standing / push-recovery policy (PPO, CPU) that works on several humanoid bodies in MuJoCo:
**Asimov 1**, **Unitree G1** and **Unitree H1**. Runs on an Apple M1 laptop.

**Full history, all checkpoints, evaluations and learnings: [TRAINING_LOG.md](TRAINING_LOG.md)** — start at its
"▶ Resume here" section.

**Current best:** `runs/switch_v6_db3i` (git tag `best-switch_v6_db3i`) — a mode switch over two students: `student_v3`
recovers from shoves, `stand_student_v3` holds a proper quiet stance (Asimov fully square; G1 still wide, H1 toes still
turned); it switches on sensed body speed at once (rotation/tilt spikes must last 3 steps) and blends back after 1 s of calm. Push recovery equals student_v3; no body ID at run time.
Watch it: `.venv/bin/mjpython play.py runs/switch_v6_db3i --robot g1`

## Milestone (2026-12-08): 5 training robots, 605 bodies, a fair benchmark and real-world flaws

The robot set grew to **11 humanoids**: 5 to train on (Asimov 1, Unitree G1, Unitree H1, Fourier N1, Apptronik Apollo)
and 6 kept unseen (Unitree R1, H1-2, H2, Booster T1, PNDbotics Adam Lite, Robotis OP3). The unseen ones are never used
in training or benchmarks, so they can test the policy later.

![The eleven humanoids: five trained on, six kept unseen](docs/images/robot_lineup_11.png)

* **One body formula, 605 bodies.** Every training robot is reshaped in body units (mass share of each segment, thigh
  and shin length, foot length, hip width, motor strength and stiffness per M·g·L), 120 variants per robot. Checked:
  every number lands within 3 % of its target, variant 0 equals the real robot exactly, left and right legs match.
* **A held-out benchmark** (`bench.py`): each real robot plus 4 formula bodies it never trained on; standing still
  3 × 30 s; shoves from 8 directions at 0.2–1.6 m/s. A shove only counts as recovered if the robot ends standing still
  on both feet, not just "didn't fall yet".
* **A real-world-flaws test** (`realgap.py`): sensor noise, estimated (not exact) body speed and height, 20/40 ms
  command delay, motor spread, payload, soft floor, all at once.
* **Best policy so far: `runs/ppo_bigpool_v1`** (one network, no robot ID):

![Best policy so far: benchmark per robot and with real-world flaws](docs/images/milestone_results_2026-12-08.png)

* **What the numbers say.** Standing still is mostly solved (Asimov and N1 15/15, Apollo 14/15). Shove recovery is
  not (8–53 %). Delay and an estimated body speed hurt the most; with all flaws at once only 3 % of shoves are recovered.
* **Tried, not better yet:** training with the flaws turned on (`ppo_real_v2`), and four Apollo rounds (support
  harness, Apollo-only, smaller steps, wider stance with its weight further forward). Apollo stands still but does not
  survive shoves. Found on the way: lowering one robot's exploration noise without lowering the learning rate made
  every update ~20× too big (fixed).

> Still simulation only, still not perfect. Details: TRAINING_LOG §5.37–5.50.
> Watch it: `.venv/bin/mjpython play.py runs/ppo_bigpool_v1_backup --robot apollo`

## Earlier milestone (2026-12-03): one policy on robots it never saw

`runs/one_student_v3` (git tag `run-53-one-policy-v3`) is **one network**: no mode switch, no robot ID. It only feels
its own joints, motor effort and body tilt. It learned from two teachers (shove recovery + quiet standing) on Asimov 1,
G1 and H1 plus randomly varied copies of them. We then ran it unchanged on three Unitree robots that were **never used
in training**: R1, H1-2 and H2.

![The six humanoids: three trained on, three never seen](docs/images/robot_lineup.png)

![How often each robot stays up: standing still and with shoves](docs/images/unseen_robots_results.png)

* Trained robots: stand still 10/10; with shoves up to 0.6 m/s 46/50 (Asimov), 43/50 (G1), 48/50 (H1).
* **R1 (unseen):** stands still 7/10, but only 17/50 under shoves.
* **H1-2 and H2 (unseen): don't stand yet.** H1-2 falls 9/10 even with no shoves; H2 falls within ~2 s.
* With the policy switched off every robot falls within 1–2 s, so the balance is learned, not a held pose.

> Still not perfect, and simulation only: no sensor noise or delay yet, two inputs (pelvis speed and height) come
> straight from the simulator, and after hard shoves the feet can stay wide. Details: TRAINING_LOG §5.27–5.28.
> Watch all six at once: `.venv/bin/mjpython play_all.py runs/one_student_v3_backup --push-every 3`

## Earlier milestone: before vs now (mode switch `switch_v6_db3i`)

> Still an experiment — the numbers below are from simulation only, and the stance isn't fully "done" yet
> (G1 still stands too wide, H1's toes still point outward). See [TRAINING_LOG.md](TRAINING_LOG.md) for every run.

### Standing posture (quiet standing, no pushes)

![Before vs now: stance of all three robots](docs/images/stance_before_now.png)

| | Asimov 1 | Unitree G1 | Unitree H1 |
|---|---|---|---|
| **Hip/waist twist** | 22° → **1°** | 29° → **13°** | 25° → **10°** |
| **Feet turned out** | 29° → **2°** | 31° → **5°** | 24° → **13°** |
| **Feet wider than normal** | +25 cm → **+5 cm** | +34 cm → **+26 cm** | +21 cm → **+2 cm** |
| **Drift while standing still (18 s)** | 1.7 → **0.0 cm** | 0.8 → **5 cm** | 9.0 → **4 cm** |

*Before* = `student_v3`, our best push-recovery policy before the posture work: it stood stable but in a wide, twisted,
staggered "boxer's stance". *Now* = `switch_v6`.

### Push recovery (random shoves, 50 paired episodes per robot)

![Before vs now: push recovery](docs/images/push_before_now.png)

*Before* = `mixed3_v3`, one plain PPO policy trained on all three robots. *Now* = `switch_v6`.
For reference, the robots with no policy at all (just motors holding the pose) fall in ~1.5–2.5 s.
The biggest gains are on the G1 and H1 (H1 at 1.0 m/s: 8.1 s → 18.2 s). Shoves of 1.4 m/s and above still knock the
robots over most of the time.

### How we got here (the experiments, in short)

1. **One policy per robot, then all three together.** A plain policy trained on Asimov learned to stand, but transferred
   to nothing (0 s gain on the G1). Training on one robot at a time made it forget the others; training all three
   together fixed the forgetting — but the policy had to *guess* which body it was in, so it hedged.
2. **Teacher–student ("know your body by feel").** A *teacher* is told each robot's body facts during training; a
   *student* only feels its motors (effort, lag, motion over the last 0.5 s) and learns to recognise the body and copy
   the teacher. At run time the robot is never told which body it is. This clearly improved the H1 (8.1 → 11.3 s at 1.0 m/s).
3. **The legs needed more room.** A bug had capped every joint correction at ±0.25 rad; the policy was pushing against
   that cap on almost every step. Giving it ±0.5 rad was the single biggest improvement of the project.
4. **Harder pushes** (up to 1.6 m/s) made the G1 and H1 tougher; a fall study showed Asimov falls by sinking because its
   45 Nm hip/knee motors max out.
5. **Posture inside one reward kept failing.** Four attempts to add "stand properly" rewards either cost 2–9 s of push
   recovery or got gamed (the robots learned to march/spin to dodge the penalty). The wide, twisted stance turned out
   to be part of *how* the policy recovered from shoves.
6. **Separating the two jobs worked — a mode switch.** `student_v3` handles shoves; a second, posture-only policy
   holds the stance once it's been calm for 1 s. Push recovery stays equal to student_v3 (23/24 tests), and the
   stance policy can be trained purely for posture.
7. **Posture practice.** Starting half the training episodes already twisted/wide (so every episode is practice at
   correcting it), plus a faster G1 simulation and 8 parallel robots, produced the current stance.

**Still open:** G1 stance width, H1 toe-out, hard pushes ≥1.4 m/s, testing on a robot it has never seen, real-robot
realism, and walking.

## Layout (old-method files)

```
omni-robot-standing-policy/
├── README.md            this file
├── TRAINING_LOG.md      lineage of every checkpoint, robot models, evals, learnings, next steps
├── scene.py             Asimov 25-DOF scene: PD actuators, stand keyframe (writes scene_stand.xml)
├── robots.py            G1 + H1 scenes and the canonical joint mapping (signs, missing joints)
├── stand_env.py         Gymnasium env: obs/action/reward, pushes, hidden body randomization
├── train.py             PPO training (Stable-Baselines3), resume, push curriculum, body mix
├── feel_net.py          history encoder ("body sense", --feel) and privileged encoder (RMA teacher, --priv)
├── rma_student.py       RMA phase 2: student learns the teacher's body code from feel history (--history, --aux-weight)
├── selfsense_probe.py   how well a student recognises its body (accuracy, R² per hidden property)
├── fall_study.py        how a policy falls (push direction, steps, torque limits, fall cause)
├── policy.py            load a run as obs -> action (plain, RMA student, or mode switch)
├── switch_policy.py     mode switch: one student recovers from shoves, another holds the quiet stance
├── stance_quality.py    quiet-standing quality (width, twist, stagger, sway, drift, …) + snapshots
├── evaluate.py          quick check: survival / falls vs push strength (10 episodes; --robot, --vary)
├── eval_stats.py        reliable comparison: 50 paired-seed episodes, 95% CIs, "better/worse" verdicts
├── play.py              watch a policy in the MuJoCo viewer (run with mjpython)
├── runs/<name>/         final_model.zip, vecnormalize.pkl, config.json, checkpoints/, TensorBoard events
├── runs/*_backup/       read-only copies of key checkpoints
├── logs/                console training logs per run
├── evals/               raw evaluation tables
└── robots_stand.png     the three robots in the shared stand pose
```

## Dependencies (sibling folders in ~/Projects)

| Folder | What | Licence |
|---|---|---|
| `../asimov-1` | menloresearch/asimov-1 (Asimov MJCF + meshes) | GPL-2.0 (software) / CERN-OHL-S (hardware) |
| `../Robot Policy Lab/Robot_Assets/unitree_lerobot/.../assets/g1` | Unitree G1 MJCF + meshes | Apache-2.0 |
| `../unitree_mujoco` | unitreerobotics/unitree_mujoco (H1 MJCF + meshes) | BSD-3-Clause |

Python env: `.venv` (Python 3.13) with `mujoco==3.4.0 gymnasium stable-baselines3 torch tensorboard pillow`.
Recreate with:

```bash
cd ~/Projects/omni-robot-standing-policy && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Common commands

Watch the best policy on any body (`asimov`, `g1`, `h1`):

```bash
cd ~/Projects/omni-robot-standing-policy && .venv/bin/mjpython play.py runs/student_v3_backup --robot h1
```

Stronger random shoves:

```bash
cd ~/Projects/omni-robot-standing-policy && .venv/bin/mjpython play.py runs/student_v3_backup --robot g1 --push-speed 1.2
```

Evaluate (exact bodies, or unseen ±25% variations):

```bash
cd ~/Projects/omni-robot-standing-policy && .venv/bin/python evaluate.py --robot asimov runs/mixed3_v3_backup runs/mixed3_v4
```

```bash
cd ~/Projects/omni-robot-standing-policy && .venv/bin/python evaluate.py --robot h1 --vary 0.25 runs/mixed3_v3_backup runs/mixed3_v4
```

Reliable comparison (first run = baseline):

```bash
cd ~/Projects/omni-robot-standing-policy && .venv/bin/python eval_stats.py runs/mixed3_v3_backup runs/student_v2_backup --robot h1 --episodes 50
```

Continue training from a checkpoint (example: balanced 3-body run with randomization):

```bash
cd ~/Projects/omni-robot-standing-policy && .venv/bin/python -u train.py --resume runs/mixed3_v4 --robot asimov,g1,h1 --randomize --name mixed3_v5 --task recover --action-limit 2.0 --steps 10000000 --push-start 0.6 --push-end 1.2 --push-prob 0.01 | tee logs/runs_mixed3_v5.log
```

RMA teacher, then student (the student never sees body info at run time):

```bash
cd ~/Projects/omni-robot-standing-policy && .venv/bin/python -u train.py --resume runs/mixed3_v3_backup --priv --robot asimov,g1,h1 --randomize --name teacher_v1 --task recover --action-limit 1.0 --steps 6000000 --push-start 0.6 --push-end 1.2
```

```bash
cd ~/Projects/omni-robot-standing-policy && .venv/bin/python -u rma_student.py --teacher runs/teacher_v1_backup --name student_v1 --steps 3000000
```

Watch the student on any body: `.venv/bin/mjpython play.py runs/student_v1 --robot h1`

TensorBoard:

```bash
cd ~/Projects/omni-robot-standing-policy && .venv/bin/tensorboard --logdir runs --port 6006
```

`train.py` flags: `--resume DIR`, `--robot asimov|g1|h1|mixed|comma,list` (envs cycle through the list),
`--randomize`, `--task stand|recover`, `--action-limit`, `--history N` (observation frames; resuming from fewer frames zero-initializes the new inputs), `--history-stride K`, `--feel` (motor torque + tracking error + conv history encoder in `feel_net.py`), `--priv` (RMA teacher with privileged body info), `--torch-threads`, `--steps`, `--envs`, `--push-start/--push-end/--push-prob`.
Before starting a new run from a checkpoint, back it up: `cp -R runs/X runs/X_backup && chmod -R a-w runs/X_backup`.
