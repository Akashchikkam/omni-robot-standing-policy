"""§5.83 Picture of the built-in step table: real simulation frames (policy off, harness on) with the angles reached.
    .venv/bin/python scripts/diag/step_table_picture.py runs/ppo_walk_v1_best asimov,h1"""
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
from policy import load_policy
from step_table_check import angles, make, run

_, _, cfg = load_policy(sys.argv[1])
W, HGT, TXT = 400, 520, 92
MOM = [("t0  stand", None), ("t2  lift right", 0.70), ("t3  right down", 0.95), ("t5  lift left", 0.20)]
F = lambda n: ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", n)
rows = []
for robot in sys.argv[2].split(","):
    e, shots = make(robot, cfg, 1.0), {}
    e.model.vis.global_.offwidth, e.model.vis.global_.offheight = max(W, 640), max(HGT, 640)
    ren = mujoco.Renderer(e.model, HGT, W)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation = 125, -6                      # seen from the front right

    def grab(name, e):
        L = e.pelvis_z0
        cam.lookat[:] = [e.data.qpos[0], e.data.qpos[1], 0.62 * L]; cam.distance = 2.5 * L
        ren.update_scene(e.data, cam); shots[name] = (ren.render().copy(), angles(e), [100 * (e.data.xpos[b][2] - z) for b, z in zip(e.foot_bodies, e._foot_z0)])

    prev = [None]

    def on_step(e, t):
        if t == 0:
            grab(MOM[0][0], e)
        if t > 200 and prev[0] is not None:
            for name, p in MOM[1:]:
                if name not in shots and prev[0] < p <= e.phase:
                    grab(name, e)
        prev[0] = e.phase

    run(e, None, False, on_step)
    row = Image.new("RGB", (W * 4, HGT + TXT), "white"); dr = ImageDraw.Draw(row)
    for i, (name, _) in enumerate(MOM):
        img, a, ft = shots[name]
        row.paste(Image.fromarray(img), (i * W, TXT))
        dr.text((i * W + 12, 6), f"{robot}   {name}", font=F(22), fill="#16181d")
        dr.text((i * W + 12, 36), f"R  hip {a[0][1]:.0f}  knee {a[1][1]:.0f}  ankle {a[2][1]:.0f}   foot {ft[1]:.1f} cm", font=F(17), fill="#f47230" if "right" in name and "lift" in name else "#5b616e")
        dr.text((i * W + 12, 60), f"L  hip {a[0][0]:.0f}  knee {a[1][0]:.0f}  ankle {a[2][0]:.0f}   foot {ft[0]:.1f} cm", font=F(17), fill="#f47230" if "left" in name else "#5b616e")
    rows.append(row)
out = Image.new("RGB", (W * 4, sum(r.height for r in rows)), "white")
y = 0
for r in rows:
    out.paste(r, (0, y)); y += r.height
out.save("logs/step_table.png"); print("-> logs/step_table.png", out.size)
