"""How *proper* is a policy's quiet standing? (no pushes)

    .venv/bin/python stance_quality.py runs/student_v3_backup [more runs...] --episodes 10

Each episode: reset, let it settle for 2 s, then measure 18 s of quiet standing (no pushes, exact bodies).
Metrics (per robot, mean over episodes):
  lean       torso tilt from vertical (deg)
  sway       pelvis horizontal wander, std (cm) and body rocking speed (deg/s RMS)
  drift      how far the pelvis travels from where it settled (cm) and turns (deg yaw)
  jitter     size of step-to-step command changes (rad, RMS) and joint speed (rad/s RMS)
  crouch     pelvis height vs its stand height (cm) and mean knee bend beyond the stand pose (deg)
  feet       foot lift-offs per 10 s (shuffling), foot sliding (cm/s), left/right weight split (%)
  effort     mean motor load (% of torque limit) and share of time any leg motor is above 80%
Optionally saves a side-view snapshot of each robot after settling (--snap).
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

import scene
from policy import load_policy
from stand_env import AsimovStandEnv, ACTION_SCALE

KNEES = [scene.POLICY_JOINTS.index("left_knee_joint"), scene.POLICY_JOINTS.index("right_knee_joint")]


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def foot_forces(env):
    """Vertical contact force under each foot (N)."""
    d, f = env.data, np.zeros(2)
    c6 = np.zeros(6)
    for k in range(d.ncon):
        con = d.contact[k]
        g = con.geom2 if con.geom1 == env.floor_id else con.geom1 if con.geom2 == env.floor_id else None
        if g is None:
            continue
        for side in (0, 1):
            if g in env.foot_geoms[side]:
                mujoco.mj_contactForce(env.model, d, k, c6)
                f[side] += abs(c6[0])
    return f


def measure(run, robot, episodes, snap_dir=None):
    act, _, cfg = load_policy(run)
    kw = dict(history=cfg.get("history", 1), history_stride=cfg.get("history_stride", 1),
              feel=cfg.get("feel", False), priv=cfg.get("priv", False), joint_limits=cfg.get("joint_limits"))
    env = AsimovStandEnv(robot=robot, push_prob=0.0, init_noise=0.05, action_limit=cfg.get("action_limit", 1.0), **kw)
    m, d = env.model, env.data
    lim = np.maximum(np.abs(m.actuator_forcerange[env.pol_act, 1]), 1e-6)
    dt = m.opt.timestep * 4
    rows = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=2000 + ep)
        rec = dict(tilt=[], xy=[], angv=[], yaw=[], dact=[], jvel=[], z=[], knee=[], lift=0, slip=[], wsplit=[],
                   load=[], over=[], st=[], twist=[])
        st0 = env._stance()
        prev_act, prev_contact, prev_feet = None, None, None
        fell = False
        for t in range(1000):
            a = act(obs)
            obs, _, term, trunc, info = env.step(a)
            if term:
                fell = True
                break
            if t < 100:            # settle 2 s
                prev_act = np.clip(a, -env.limit_vec, env.limit_vec)
                prev_contact = env._foot_contacts().copy()
                prev_feet = np.array([d.xpos[b][:2] for b in env.foot_bodies])
                continue
            g = env._gravity_in_base()
            rec["tilt"].append(np.degrees(np.arccos(np.clip(-g[2], -1, 1))))
            rec["xy"].append(d.qpos[0:2].copy())
            rec["angv"].append(np.degrees(np.linalg.norm(d.qvel[3:5])))
            rec["yaw"].append(np.degrees(yaw_of(d.qpos[3:7])))
            ca = np.clip(a, -env.limit_vec, env.limit_vec)
            rec["dact"].append(np.sqrt(np.mean((env.valid * ACTION_SCALE * (ca - prev_act)) ** 2)))
            prev_act = ca
            rec["jvel"].append(np.sqrt(np.mean((env.valid * d.qvel[env.pol_vadr]) ** 2)))
            rec["z"].append(d.qpos[2] - env.pelvis_z0)
            rec["knee"].append(np.degrees(np.mean(np.abs(d.qpos[env.pol_qadr[KNEES]]) - np.abs(env.q_default[env.pol_qadr[KNEES]]))))
            c = env._foot_contacts()
            rec["lift"] += int(np.sum(prev_contact & ~c))
            feet = np.array([d.xpos[b][:2] for b in env.foot_bodies])
            v = np.linalg.norm(feet - prev_feet, axis=1) / dt
            rec["slip"].append(np.sum(v * c) / max(c.sum(), 1) * 100)
            prev_contact, prev_feet = c.copy(), feet
            ff = foot_forces(env)
            if ff.sum() > 1:
                rec["wsplit"].append(100 * ff[0] / ff.sum())
            load = env.valid * np.abs(d.actuator_force[env.pol_act]) / lim
            rec["load"].append(load[env.valid > 0].mean() * 100)
            rec["over"].append(float((load > 0.8).any()))
            rec["st"].append(env._stance() - st0)
            yj = [scene.POLICY_JOINTS.index(j) for j in ("left_hip_yaw_joint", "right_hip_yaw_joint", "waist_yaw_joint")]
            rec["twist"].append(np.degrees(np.mean(np.abs((env.valid * (d.qpos[env.pol_qadr] - env.q_default[env.pol_qadr]))[yj]))))
        if snap_dir is not None and ep == 0 and not fell:
            r = mujoco.Renderer(m, 360, 300)
            cam = mujoco.MjvCamera(); cam.lookat[:] = [d.qpos[0], d.qpos[1], env.pelvis_z0 * 0.8]
            cam.distance, cam.elevation, cam.azimuth = env.pelvis_z0 * 3.2, -5, 90       # side view
            r.update_scene(d, cam); side = r.render()
            cam.azimuth = 180                                                           # front view
            r.update_scene(d, cam); front = r.render()
            from PIL import Image
            Image.fromarray(np.concatenate([front, side], 1)).save(snap_dir / f"{Path(run).name}_{robot}.png")
        if fell or len(rec["tilt"]) < 10:
            rows.append(dict(fell=True)); continue
        xy = np.array(rec["xy"]); yaw = np.unwrap(np.radians(rec["yaw"]))
        rows.append(dict(
            fell=False,
            lean_deg=np.mean(rec["tilt"]),
            sway_cm=np.linalg.norm(xy.std(0)) * 100,
            rock_degps=np.sqrt(np.mean(np.square(rec["angv"]))),
            drift_cm=np.linalg.norm(xy[-1] - xy[0]) * 100,
            turn_deg=abs(np.degrees(yaw[-1] - yaw[0])),
            jitter_rad=np.mean(rec["dact"]),
            jvel_rads=np.mean(rec["jvel"]),
            sink_cm=np.mean(rec["z"]) * 100,
            knee_extra_deg=np.mean(rec["knee"]),
            lifts_per10s=rec["lift"] / (len(rec["tilt"]) * dt) * 10,
            slip_cmps=np.mean(rec["slip"]),
            left_weight_pct=np.mean(rec["wsplit"]) if rec["wsplit"] else float("nan"),
            load_pct=np.mean(rec["load"]),
            over80_pct=np.mean(rec["over"]) * 100,
            width_extra_cm=np.mean([x[0] for x in rec["st"]]) * 100,
            stagger_cm=abs(np.mean([x[1] for x in rec["st"]])) * 100,
            toe_deg=np.degrees(np.mean([abs(x[2]) + abs(x[3]) for x in rec["st"]]) / 2),
            twist_deg=np.mean(rec["twist"]),
        ))
    ok = [r for r in rows if not r["fell"]]
    out = {k: float(np.mean([r[k] for r in ok])) for k in ok[0] if k != "fell"} if ok else {}
    out["falls"] = sum(r["fell"] for r in rows)
    return out


LABELS = [
    ("falls", "falls (quiet standing)", "{:.0f}"),
    ("width_extra_cm", "feet wider than start, cm", "{:+.0f}"),
    ("stagger_cm", "one foot ahead, cm", "{:.1f}"),
    ("toe_deg", "feet turned, deg", "{:.0f}"),
    ("twist_deg", "hip/waist twist, deg", "{:.0f}"),
    ("lean_deg", "lean, deg", "{:.1f}"),
    ("sway_cm", "sway, cm", "{:.2f}"),
    ("rock_degps", "rocking, deg/s", "{:.1f}"),
    ("drift_cm", "drift over 18 s, cm", "{:.1f}"),
    ("turn_deg", "turn over 18 s, deg", "{:.1f}"),
    ("jitter_rad", "command jitter, rad/step", "{:.3f}"),
    ("jvel_rads", "joint speed, rad/s", "{:.2f}"),
    ("sink_cm", "pelvis vs stand height, cm", "{:+.1f}"),
    ("knee_extra_deg", "extra knee bend, deg", "{:+.1f}"),
    ("lifts_per10s", "foot lift-offs per 10 s", "{:.1f}"),
    ("slip_cmps", "foot sliding, cm/s", "{:.2f}"),
    ("left_weight_pct", "weight on left foot, %", "{:.0f}"),
    ("load_pct", "motor load, % of limit", "{:.0f}"),
    ("over80_pct", "time any motor >80%, %", "{:.0f}"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--robots", nargs="+", default=["asimov", "g1", "h1"])
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--snap", action="store_true", help="save front+side snapshots to evals/stance/")
    args = ap.parse_args()
    out = Path("evals/stance"); out.mkdir(parents=True, exist_ok=True)
    allres = {}
    for run in args.runs:
        for robot in args.robots:
            allres[(Path(run).name, robot)] = measure(run, robot, args.episodes, out if args.snap else None)
    cols = list(allres)
    print(f"Quiet standing (no pushes), {args.episodes} episodes x 18 s after a 2 s settle\n")
    print(f"{'':30}" + "".join(f"{(r.replace('_backup','') + ' ' + b):>22}" for r, b in cols))
    for key, label, fmt in LABELS:
        print(f"{label:30}" + "".join(f"{fmt.format(allres[c].get(key, float('nan'))):>22}" for c in cols))
    (out / "stance_quality.json").write_text(json.dumps({f"{r}|{b}": v for (r, b), v in allres.items()}, indent=1))


if __name__ == "__main__":
    main()
