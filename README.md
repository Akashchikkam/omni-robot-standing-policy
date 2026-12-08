# omni-robot-standing-policy

> **⚠️ Work in progress — not yet in a useful state.**
> This is an experimental research log, not a finished or production-ready policy. We are still exploring
> ideas and possibilities, and results change from run to run. Everything here is **simulation-only** (MuJoCo);
> nothing has been tested on a real robot. Interfaces, file layout and checkpoints may change without notice.

Train one standing / push-recovery policy (PPO, CPU) that works on several humanoid bodies in MuJoCo:
**Asimov 1**, **Unitree G1** and **Unitree H1**. Runs on an Apple M1 laptop.

**Full history, all checkpoints, evaluations and learnings: [TRAINING_LOG.md](TRAINING_LOG.md)** — start at its
"▶ Resume here" section.

**Current best:** `runs/switch_v6_db3i` (git tag `best-switch_v6_db3i`) — a mode switch over two students: `student_v3`
recovers from shoves, `stand_student_v3` holds a proper quiet stance (Asimov fully square; G1 still wide, H1 toes still
turned); it switches on sensed body speed at once (rotation/tilt spikes must last 3 steps) and blends back after 1 s of calm. Push recovery equals student_v3; no body ID at run time.
Watch it: `.venv/bin/mjpython play.py runs/switch_v6_db3i --robot g1`

## Latest milestone (2026-12-08): 5 training robots, 605 bodies, a fair benchmark and real-world flaws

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

## Layout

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
