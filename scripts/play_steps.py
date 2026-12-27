"""§5.86 Watch a stepping policy on several robots side by side, NO support. Each robot stands 2 s, then steps in place;
after a fall it lies for 1 s and starts again (also after 12 s, or --secs; --endless: walks on until it falls, the camera jumps ahead every 3 m, a line per minute). Close the window to stop.
    .venv/bin/mjpython scripts/play_steps.py runs/ppo_step_v3 [robots] [--harness 1] [--speed 0.1] [--secs 30 | --endless] [--shove 0.5] [--formula 0.1] [--picture out.png [--at 1.2,3.4] | --video out.mp4] [--gap 1.4] [--size 1920x1080] [--cam distance,azimuth,elevation,height] [--clean | --front]      (--front: front view; --clean: front view without the side panels)"""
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
SHOVE = float(args[args.index("--shove") + 1]) if "--shove" in args else 0.0      # m/s, 4 s into every walk: forward, back, left, right in turn
names = args[1].split(",") if len(args) > 1 and not args[1].startswith("--") else ["asimov", "op3", "n1", "g1fast", "h1", "apollo"]
play_all.robot_spec = lambda n: robots.build_holdout_spec(n) if n in robots.HOLDOUT else robots.build_extra_spec(n) if n in robots.EXTRA else robots.base_spec(n)[0]   # viewing only
GAP, WAIT, SECS = float(args[args.index("--gap") + 1]) if "--gap" in args else 1.4, 2.0, float(args[args.index("--secs") + 1]) if "--secs" in args else 12.0
ENDLESS = "--endless" in args
SECS = 1e9 if ENDLESS else SECS

act, _, cfg = load_policy(args[0])
envs = [make(r, cfg, H) for r in names]
cm = play_all.combined_scene(names, GAP)
cd = mujoco.MjData(cm)
if "--formula" in args:                             # another share of the step formula than the policy was trained with
    [e.set_formula(float(args[args.index("--formula") + 1])) for e in envs]
links = [play_all.joint_links(e.model, cm, f"r{i}_") for i, e in enumerate(envs)]
obs, t, down, tries = [], [0] * len(envs), [0] * len(envs), [0] * len(envs)
at_x, falls, clock = [0.0] * len(envs), [0] * len(envs), 0             # --endless: a fallen robot starts again next to the others


def front():
    return float(np.median([x + e.data.qpos[0] for x, e in zip(at_x, envs)]))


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
    global clock
    clock += 1
    if ENDLESS and clock % 3000 == 0:
        print(f"{clock // 3000} min: " + "  ".join(f"{n} {max(0.0, k / 50 - WAIT):.0f} s up, {f} falls" for n, k, f in zip(names, t, falls)), flush=True)
    for i, e in enumerate(envs):
        if down[i]:                                    # lies where it fell for 1 s
            down[i] += 1
            if down[i] > 50:
                at_x[i] = front() if ENDLESS else 0.0
                obs[i] = start(i)
        else:
            if t[i] == int(WAIT * 50):
                e.set_command([V, 0, 0], stepping=True)
            if SHOVE and t[i] == int((WAIT + 4) * 50):
                k = (tries[i] - 1) % 4
                e.data.qvel[:2] += SHOVE * np.array([(1, 0), (-1, 0), (0, 1), (0, -1)][k])
                print(f"{names[i]:9s} shoved {('forward', 'back', 'left', 'right')[k]}", flush=True)
            obs[i], _, term, _, _ = e.step(act(obs[i]))
            t[i] += 1
            s = t[i] / 50 - WAIT
            if term:
                print(f"{names[i]:9s} fell " + (f"{s:.1f} s after the step command, made {e._steps_made} of {e._steps_asked} steps" if s > 0 else "while standing"), flush=True)
                down[i], falls[i] = 1, falls[i] + 1
            elif s >= SECS:
                print(f"{names[i]:9s} stayed up {SECS:.0f} s, made {e._steps_made} of {e._steps_asked} steps", flush=True)
                obs[i] = start(i)
        for a, b, n in links[i]:
            cd.qpos[b:b + n] = e.data.qpos[a:a + n]
        cd.qpos[links[i][0][1] + 1] += i * GAP
        cd.qpos[links[i][0][1]] += at_x[i]
    mujoco.mj_kinematics(cm, cd)


if "--test" in args:                                   # no window: 4 s of everything
    for _ in range(200):
        tick()
    sys.exit("test ok")
if "--picture" in args or "--video" in args:           # no window: one picture 5 s into the walk, or one round as a real-time mp4
    W, HT = (int(x) for x in (args[args.index("--size") + 1] if "--size" in args else "1920x1080").split("x"))
    dist, az, el, high = (float(x) for x in args[args.index("--cam") + 1].split(",")) if "--cam" in args else (1.0 * len(envs), 180, -8, 0.8)
    cm.vis.global_.offwidth, cm.vis.global_.offheight, cm.vis.quality.shadowsize = W, HT, 8192
    cam, opt, r = mujoco.MjvCamera(), mujoco.MjvOption(), mujoco.Renderer(cm, HT, W)
    cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = [0.6, (len(envs) - 1) * GAP / 2, high], dist, el, az
    opt.sitegroup[:] = 0

    def shot():
        mujoco.mj_comPos(cm, cd); mujoco.mj_camlight(cm, cd)
        r.update_scene(cd, cam, opt)
        return r.render()

    if "--picture" in args:
        from PIL import Image
        out = args[args.index("--picture") + 1]
        at = [float(x) for x in args[args.index("--at") + 1].split(",")] if "--at" in args else [5.0]      # seconds into the walk
        for k in range(int((WAIT + max(at)) * 50)):
            tick()
            now = round((k + 1) / 50 - WAIT, 2)
            if now in at:
                tilt = [np.degrees(np.arccos(np.clip(e.data.xmat[1][8], -1, 1))) for e in envs]
                lift = [abs(e.data.xpos[e.foot_bodies[0]][2] - e.data.xpos[e.foot_bodies[1]][2]) * 100 for e in envs]
                print(f"{now:.2f} s  tilt deg " + " ".join(f"{x:4.0f}" for x in tilt) + "  foot lift cm " + " ".join(f"{x:4.1f}" for x in lift), flush=True)
                Image.fromarray(shot()).save(out if len(at) == 1 else out.replace(".png", f"_{now:.2f}.png"))
        sys.exit("picture saved")
    import subprocess                                  # scripts/video_encoder.swift, compiled: swiftc -O scripts/video_encoder.swift -o post_kit/.enc
    out = args[args.index("--video") + 1]
    enc = subprocess.Popen(["post_kit/.enc", out, str(W), str(HT), "50", "12000000"], stdin=subprocess.PIPE)
    for k in range(int((WAIT + SECS) * 50) - 1):
        tick()
        if k >= 50:                                    # 1 s of standing, then the whole walk
            f = shot()
            enc.stdin.write(np.dstack([f[:, :, 2], f[:, :, 1], f[:, :, 0], np.full(f.shape[:2], 255, np.uint8)]).tobytes())
        if k % 100 == 99:
            print(f"{out}: {k // 50 + 1} of {WAIT + SECS:.0f} s", flush=True)
    enc.stdin.close(); enc.wait()
    print(f"{out} saved, falls: {[n for n, d in zip(names, down) if d] or 'none'}", flush=True)
    sys.exit()
CLEAN = "--clean" in args
with mujoco.viewer.launch_passive(cm, cd, show_left_ui=not CLEAN, show_right_ui=not CLEAN) as v:
    v.cam.lookat[:] = [0, (len(envs) - 1) * GAP / 2, 0.7]
    v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.1 * len(envs) * GAP + 2, -10, 135 if V else 180
    if CLEAN or "--front" in args:
        v.cam.lookat[0], v.cam.distance, v.cam.azimuth = 0.6, 1.25 * len(envs) + 0.5, 168
        v.opt.sitegroup[:] = 0
    v.sync()
    n, busy, was = 0, 0.0, front()
    while v.is_running():
        t0 = time.time()
        tick()
        if ENDLESS and front() - was > 3.0:            # the camera stands still (a moving one makes the floor look like it slides), then jumps 3 m ahead
            v.cam.lookat[0], was = v.cam.lookat[0] + 3.0, was + 3.0
        v.sync(state_only=True)                        # the model never changes: copying it every frame made many robots play in slow motion
        n, busy = n + 1, busy + time.time() - t0
        if n == 100:
            print(f"speed check: {busy / n * 1000:.0f} ms per frame (real time needs 20 or less)", flush=True)
        time.sleep(max(0.0, 0.02 - (time.time() - t0)))
