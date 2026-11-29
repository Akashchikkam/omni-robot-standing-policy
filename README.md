# omni-robot-standing-policy

> **⚠️ Work in progress — not yet in a useful state.**
> This is an experimental research log, not a finished or production-ready policy. We are still exploring
> ideas and possibilities, and results change from run to run. Everything here is **simulation-only** (MuJoCo);
> nothing has been tested on a real robot. Interfaces, file layout and checkpoints may change without notice.
> Use it to follow along or borrow ideas — not as something to deploy.

Train one standing / push-recovery policy (PPO, CPU) that works on several humanoid bodies in MuJoCo:
**Asimov 1**, **Unitree G1** and **Unitree H1**. Runs on an Apple M1 laptop.

**Full history, all checkpoints, evaluations and learnings: [TRAINING_LOG.md](TRAINING_LOG.md)** — start at its
"▶ Resume here" section.

**Current best:** `runs/switch_v6` (git tag `best-switch_v6`) — a mode switch over two students: `student_v3` recovers
from shoves, `stand_student_v3` holds a proper quiet stance (Asimov fully square; G1 still wide, H1 toes still turned); it
switches on sensed motion and blends back after 1 s of calm. Push recovery equals student_v3; no body ID at run time.
Watch it: `.venv/bin/mjpython play.py runs/switch_v6 --robot g1`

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
