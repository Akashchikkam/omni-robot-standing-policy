"""README pictures for the new method (no extra installs: MuJoCo's own renderer + Pillow).
    .venv/bin/python make_images.py [lineup] [bodies] [charts]      (default: all three)
  docs/images/new_method_lineup.png   the 11 real robots after 3 s under ONE policy (runs/ppo_grid_v6_best), true scale
  docs/images/generated_bodies.png    8 generated bodies (bodies/pool_grid, 51-183 cm) under the same policy
  docs/images/results_by_phase.png    standing / shoves / walking / stepping: best result so far per phase
  docs/images/standing_per_robot.png  standing test per robot (5 starts x 10 s), trained vs never-trained robots"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OMNI_TRAIN_ON", "h1_2,h2,adam_lite")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RUN = "runs/ppo_grid_v6_best"
OUT = Path("docs/images")
ROBOTS = ("asimov", "g1fast", "h1", "n1", "apollo", "h1_2", "h2", "adam_lite", "r1", "t1", "op3")
NICE = dict(asimov="Asimov 1", g1fast="Unitree G1", h1="Unitree H1", n1="Fourier N1", apollo="Apptronik Apollo",
            h1_2="Unitree H1-2", h2="Unitree H2", adam_lite="PNDbotics Adam Lite", r1="Unitree R1", t1="Booster T1",
            op3="Robotis OP3")
TRAINED = {"asimov", "g1fast", "h1", "n1", "apollo", "h1_2", "h2", "adam_lite"}
INK, INK2, GRID, BG = (25, 25, 25), (102, 102, 102), (225, 225, 225), (255, 255, 255)
BLUE, ORANGE = (0x25, 0x7d, 0xe0), (0xf4, 0x72, 0x30)          # categorical slots 1, 2 (validated default palette)


def font(size, bold=False):
    for f in (("/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf"),
              "/System/Library/Fonts/Helvetica.ttc"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def make_env(robot, cfg, pool=None, body=None):
    from stand_env import AsimovStandEnv
    a = cfg["args"]
    e = AsimovStandEnv(task="recover9", push_prob=0.0, init_noise=0.0, action_limit=cfg["action_limit"], robot="asimov" if pool else robot,
                       history=cfg["history"], history_stride=cfg["history_stride"], feel=cfg["feel"], priv=cfg["priv"],
                       joint_limits=cfg["joint_limits"])
    if pool:
        e.set_body_pool(pool, [robot], cache=2)
        e.force_body = body
    if a.get("angle_language"):
        e.set_angle_language(True)
    if a.get("foot_level"):
        e.set_foot_level(a["foot_level"], float(str(a.get("foot_cap") or "0.5").split(":")[-1]), bool(a.get("foot_level_roll")))
    return e


def settle_and_render(e, act, seconds=3.0, size=(300, 640), dist=3.3, look_z=0.82, seed=0):
    """Run the policy for `seconds`, then a photo from the front-left. Same camera for every robot -> true scale."""
    obs = e.reset(seed=seed)[0]
    if hasattr(e, "ideal_stance") and not getattr(e, "_stance_set", False):
        pass
    fell = False
    for _ in range(int(seconds / 0.02)):
        obs, _, term, _, _ = e.step(act(obs))
        if term:
            fell = True
            break
    m, d = e.model, e.data
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, size[0]), max(m.vis.global_.offheight, size[1])
    r = mujoco.Renderer(m, size[1], size[0])
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [d.qpos[0], d.qpos[1], look_z]
    cam.distance, cam.azimuth, cam.elevation = dist, 150.0, -6.0
    r.update_scene(d, cam)
    img = Image.fromarray(r.render())
    r.close()
    return img, fell


def lineup():
    from policy import load_policy
    act, _, cfg = load_policy(RUN)
    tiles = []
    for rb in ROBOTS:
        e = make_env(rb, cfg)
        e.set_stance({rb: e.ideal_stance()})
        img, fell = settle_and_render(e, act)
        tiles.append((rb, img, fell))
        print(f"  {rb:9s} {'FELL' if fell else 'standing'}", flush=True)
    W, H, top, lab = 300, 640, 70, 64
    canvas = Image.new("RGB", (W * len(tiles), top + H + lab), BG)
    dr = ImageDraw.Draw(canvas)
    dr.text((16, 14), "One policy, no robot ID: 11 humanoids after 3 s (true scale, same camera)", font=font(30, True), fill=INK)
    dr.text((16, 48), f"policy {RUN.split('/')[-1]}  -  blue: trained on, orange: never seen in training", font=font(18), fill=INK2)
    for i, (rb, img, fell) in enumerate(tiles):
        canvas.paste(img, (i * W, top))
        col = BLUE if rb in TRAINED else ORANGE
        dr.rectangle([i * W + 12, top + H + 14, i * W + 26, top + H + 28], fill=col)
        dr.text((i * W + 34, top + H + 10), NICE[rb], font=font(18, True), fill=INK)
        dr.text((i * W + 34, top + H + 34), ("trained" if rb in TRAINED else "never seen") + ("  - FELL" if fell else ""),
                font=font(16), fill=INK2)
    canvas.save(OUT / "new_method_lineup.png", optimize=True)
    print("->", OUT / "new_method_lineup.png")


def bodies():
    """8 generated bodies across the height range, standing under the same policy."""
    from policy import load_policy
    act, _, cfg = load_policy(RUN)
    src = Path("bodies/pool_grid")
    allb = [(float(m[2]), float(m[1]), f) for f in src.glob("g_m*_p0.0.json")
            if (m := re.match(r"g_m([\d.]+)_h([\d.]+)_p", f.stem))]
    hs = sorted({h for h, _, _ in allb})
    picks = []
    for target in (51, 70, 88, 106, 124, 142, 162, 183):
        h = min(hs, key=lambda x: abs(x - target))
        want = 70.0 * (h / 175.0) ** 3                    # realistic mass for that height (mass grows with height^3)
        picks.append(min((b for b in allb if b[0] == h), key=lambda b: abs(b[1] - want))[2])
    with tempfile.TemporaryDirectory() as tmp:
        for f in picks:
            for suf in (".json", ".mjb"):
                os.symlink(f.with_suffix(suf).resolve(), Path(tmp) / f.with_suffix(suf).name)
        tiles = []
        for f in picks:
            base = json.loads(f.read_text())["base"]
            e = make_env(base, cfg, pool=tmp, body=f.stem)
            img, fell = settle_and_render(e, act, size=(240, 560), dist=3.0, look_z=0.72)
            m = re.match(r"g_m([\d.]+)_h([\d.]+)_p", f.stem)
            tiles.append((f"{float(m[2]):.0f} cm, {float(m[1]):.1f} kg", img, fell))
            print(f"  {f.stem} {'FELL' if fell else 'standing'}", flush=True)
    W, H, top, lab = 240, 560, 70, 44
    canvas = Image.new("RGB", (W * len(tiles), top + H + lab), BG)
    dr = ImageDraw.Draw(canvas)
    dr.text((16, 14), "Generated training bodies: 51 cm to 183 cm, same body formula", font=font(28, True), fill=INK)
    dr.text((16, 48), "8 of 179,540 bodies, each after 3 s under the same policy (true scale)", font=font(18), fill=INK2)
    for i, (t, img, fell) in enumerate(tiles):
        canvas.paste(img, (i * W, top))
        dr.text((i * W + 14, top + H + 10), t + ("  FELL" if fell else ""), font=font(17, True), fill=INK)
    canvas.save(OUT / "generated_bodies.png", optimize=True)
    print("->", OUT / "generated_bodies.png")


def hbar_chart(path, title, sub, rows, xmax, unit_fmt, legend=None, color_of=None, width=1100):
    """Static horizontal bar chart: thin bars, 4 px rounded ends, recessive grid, values in text ink."""
    rh, left, top = 44, 300, 110
    H = top + rh * len(rows) + 70
    im = Image.new("RGB", (width, H), BG)
    dr = ImageDraw.Draw(im)
    dr.text((24, 18), title, font=font(28, True), fill=INK)
    dr.text((24, 56), sub, font=font(18), fill=INK2)
    plot_w = width - left - 150
    for k in range(0, 5):
        x = left + plot_w * k / 4
        dr.line([x, top - 6, x, top + rh * len(rows)], fill=GRID, width=1)
        dr.text((x - 14, top + rh * len(rows) + 6), unit_fmt(xmax * k / 4), font=font(15), fill=INK2)
    for i, (label, val, note, key) in enumerate(rows):
        y = top + i * rh
        dr.text((24, y + 8), label, font=font(19), fill=INK)
        w = max(plot_w * val / xmax, 0)
        col = color_of(key) if color_of else BLUE
        if w > 0:
            dr.rounded_rectangle([left, y + 10, left + w, y + rh - 12], radius=4, fill=col)
        else:
            dr.line([left, y + 10, left, y + rh - 12], fill=INK2, width=2)
        dr.text((left + w + 10, y + 8), note, font=font(18, True), fill=INK)
    if legend:
        x = 24
        for name, col in legend:
            dr.rectangle([x, H - 34, x + 14, H - 20], fill=col)
            dr.text((x + 22, H - 38), name, font=font(17), fill=INK2)
            x += 30 + int(dr.textlength(name, font=font(17)))
    im.save(path, optimize=True)
    print("->", path)


def charts():
    stood = {}
    for ln in Path(RUN, "check.txt").read_text().splitlines():
        m = re.match(r"(\S+)\s+stood (\d+)/(\d+)", ln)
        if m:
            stood[m[1]] = (int(m[2]), int(m[3]))
    tot = sum(s for s, _ in stood.values()), sum(n for _, n in stood.values())
    shoves = [int(m[1]) for m in re.finditer(r"shoves survived\s+(\d+)/16", Path("runs/ppo_shove_v1_best/shoves.txt").read_text())]
    rows = [("Standing still", 100 * tot[0] / tot[1], f"{tot[0]}/{tot[1]} starts ({100 * tot[0] / tot[1]:.0f} %)", 0),
            ("Recovering from shoves", 100 * sum(shoves) / (16 * len(shoves)),
             f"{sum(shoves)}/{16 * len(shoves)} shoves ({100 * sum(shoves) / (16 * len(shoves)):.0f} %)", 0),
            ("Stepping in place", 0.0, "0/8 robots step (not learned yet)", 0),
            ("Walking on command", 0.0, "0/44 commands (not learned yet)", 0)]
    hbar_chart(OUT / "results_by_phase.png", "Where the one policy stands today (11 robots, simulation)",
               "best run per phase: standing ppo_grid_v6_best, shoves ppo_shove_v1_best, stepping ppo_step_v1, walking ppo_walk_v1/v2",
               rows, 100, lambda v: f"{v:.0f} %")
    rows = [(NICE[r], 100 * stood[r][0] / stood[r][1], f"{stood[r][0]}/{stood[r][1]}", r) for r in ROBOTS if r in stood]
    hbar_chart(OUT / "standing_per_robot.png", "Standing test per robot: 5 starts x 10 s, no shoves",
               f"policy {RUN.split('/')[-1]}, each robot in its own ideal stand pose", rows, 100, lambda v: f"{v:.0f} %",
               legend=[("trained on", BLUE), ("never seen in training", ORANGE)],
               color_of=lambda r: BLUE if r in TRAINED else ORANGE)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [a for a in sys.argv[1:] if not a.startswith("-")] or ["lineup", "bodies", "charts"]
    for j in jobs:
        print(f"== {j}", flush=True)
        dict(lineup=lineup, bodies=bodies, charts=charts)[j]()
