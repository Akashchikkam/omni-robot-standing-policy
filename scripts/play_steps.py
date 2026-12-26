"""§5.86 Watch a stepping policy on several robots side by side, NO support. Each robot stands 2 s, then steps in place;
after a fall it lies for 1 s and starts again (also after 12 s). Close the window to stop.
    .venv/bin/mjpython scripts/play_steps.py runs/ppo_step_v3 [robots] [--harness 1] [--speed 0.1] [--picture out.png] [--clean | --front]      (--front: front view; --clean: front view without the side panels)"""
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
import play_all
import robots
from policy import load_policy
from step_table_check import make

args = sys.argv[1:]
H = float(args[args.index("--harness") + 1]) if "--harness" in args else 0.0
V = float(args[args.index("--speed") + 1]) if "--speed" in args else 0.0      # forward speed, body units (walking runs, §5.97)
names = args[1].split(",") if len(args) > 1 and not args[1].startswith("--") else ["asimov", "op3", "n1", "g1fast", "h1", "apollo"]
play_all.robot_spec = lambda n: robots.build_holdout_spec(n) if n in robots.HOLDOUT else robots.build_extra_spec(n) if n in robots.EXTRA else robots.base_spec(n)[0]   # viewing only
GAP, WAIT, SECS = 1.4, 2.0, 12.0

act, _, cfg = load_policy(args[0])
envs = [make(r, cfg, H) for r in names]
cm = play_all.combined_scene(names, GAP)
cd = mujoco.MjData(cm)
links = [play_all.joint_links(e.model, cm, f"r{i}_") for i, e in enumerate(envs)]
obs, t, down, tries = [], [0] * len(envs), [0] * len(envs), [0] * len(envs)


def start(i):
    e = envs[i]
    e.init_noise = 0.02
    e.set_command([0, 0, 0], stepping=False)
    o = e.reset(seed=tries[i])[0]
    e.max_steps, t[i], down[i] = 10 ** 6, 0, 0
    tries[i] += 1
    return o


obs = [start(i) for i in range(len(envs))]
print(f"{args[0]}, harness {H:g}, speed {V:g}. Robots, one end of the row to the other: {', '.join(names)}", flush=True)


def tick(show=True):
    for i, e in enumerate(envs):
        if down[i]:                                    # lies where it fell for 1 s
            down[i] += 1
            if down[i] > 50:
                obs[i] = start(i)
        else:
            if t[i] == int(WAIT * 50):
                e.set_command([V, 0, 0], stepping=True)
            obs[i], _, term, _, _ = e.step(act(obs[i]))
            t[i] += 1
            s = t[i] / 50 - WAIT
            if term:
                print(f"{names[i]:9s} fell " + (f"{s:.1f} s after the step command, made {e._steps_made} of {e._steps_asked} steps" if s > 0 else "while standing"), flush=True)
                down[i] = 1
            elif s >= SECS:
                print(f"{names[i]:9s} stayed up {SECS:.0f} s, made {e._steps_made} of {e._steps_asked} steps", flush=True)
                obs[i] = start(i)
        for a, b, n in links[i]:
            cd.qpos[b:b + n] = e.data.qpos[a:a + n]
        cd.qpos[links[i][0][1] + 1] += i * GAP
    mujoco.mj_kinematics(cm, cd)


if "--test" in args:                                   # no window: 4 s of everything
    for _ in range(200):
        tick()
    sys.exit("test ok")
if "--picture" in args:                                # no window: one picture 5 s into the walk
    from PIL import Image
    for _ in range(350):
        tick()
    mujoco.mj_comPos(cm, cd); mujoco.mj_camlight(cm, cd)
    cm.vis.global_.offwidth, cm.vis.global_.offheight = 1920, 1080
    cam, opt = mujoco.MjvCamera(), mujoco.MjvOption()
    cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = [0.6, (len(envs) - 1) * GAP / 2, 0.8], 1.0 * len(envs), -8, 180
    opt.sitegroup[:] = 0
    r = mujoco.Renderer(cm, 1080, 1920)
    r.update_scene(cd, cam, opt)
    Image.fromarray(r.render()[270:850]).save(args[args.index("--picture") + 1])
    sys.exit("picture saved")
CLEAN = "--clean" in args
with mujoco.viewer.launch_passive(cm, cd, show_left_ui=not CLEAN, show_right_ui=not CLEAN) as v:
    v.cam.lookat[:] = [0, (len(envs) - 1) * GAP / 2, 0.7]
    v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.1 * len(envs) * GAP + 2, -10, 135 if V else 180
    if CLEAN or "--front" in args:
        v.cam.lookat[0], v.cam.distance, v.cam.azimuth = 0.6, 1.25 * len(envs) + 0.5, 168
        v.opt.sitegroup[:] = 0
    v.sync()
    n, busy = 0, 0.0
    while v.is_running():
        t0 = time.time()
        tick()
        v.sync(state_only=True)                        # the model never changes: copying it every frame made many robots play in slow motion
        n, busy = n + 1, busy + time.time() - t0
        if n == 100:
            print(f"speed check: {busy / n * 1000:.0f} ms per frame (real time needs 20 or less)", flush=True)
        time.sleep(max(0.0, 0.02 - (time.time() - t0)))
