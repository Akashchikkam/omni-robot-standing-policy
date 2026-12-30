"""§5.112 All robots in ONE physics world: one floor, one simulation, robots push each other when they touch. No support.
Each robot still gets only its own sensor data (the policy does not see the others). A fallen robot lies there 2 s, then starts
again in its lane next to the others as soon as that place is free. The camera stands still and jumps ahead every 3 m.
    .venv/bin/mjpython scripts/play_world.py runs/ppo_walk_v11 h2,n1 [--speed 0.1] [--side 0.04] [--turn 0.15] [--gap 1.4] [--seconds 30 (no window, prints the result)]
    ... g1fast,n1 --face 1.5      pairs face to face (1st against 2nd, 3rd against 4th ...), 1.5 m apart, walking into each other;
                                each pair starts again after a fall or 20 s; --gap = room between the pairs"""
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
import torch

sys.path.insert(0, "."); sys.path.insert(0, "scripts/diag")
torch.set_num_threads(1)
import play_all
import robots
from policy import load_policy
from step_table_check import make

args = sys.argv[1:]
opt = lambda k, d: type(d)(args[args.index(k) + 1]) if k in args else d
names, V, GAP, SECONDS, WAIT = args[1].split(","), opt("--speed", 0.1), opt("--gap", 1.4), opt("--seconds", 0.0), 2.0
FACE = opt("--face", 0.0)
assert not FACE or len(names) % 2 == 0, "--face needs an even number of robots (a name may be used twice)"
play_all.robot_spec = lambda n: robots.build_holdout_spec(n) if n in robots.HOLDOUT else robots.build_extra_spec(n) if n in robots.EXTRA else robots.base_spec(n)[0]   # viewing only

act, _, cfg = load_policy(args[0])
envs = [make(r, cfg, 0.0) for r in names]
W = play_all.combined_scene(names, GAP)
O = mujoco.mjtObj
PLANE = mujoco.mjtGeom.mjGEOM_PLANE


class Link:
    """Where robot i sits in the world; its body, motor and contact numbers are copied from the model it is tested with."""
    def __init__(self, i, e):
        m, p = e.model, f"r{i}_"                          # some parts have no name: robots sit in the world one after the other, in the same order
        k0 = {n: sum(getattr(x.model, n) - (n == "nbody") for x in envs[:i]) for n in ("nbody", "njnt", "nu")}
        body, self.u = 1 + k0["nbody"] + np.arange(m.nbody - 1), k0["nu"] + np.arange(m.nu)
        for kind, own, world in ((O.mjOBJ_BODY, range(1, m.nbody), body), (O.mjOBJ_JOINT, range(m.njnt), k0["njnt"] + np.arange(m.njnt)), (O.mjOBJ_ACTUATOR, range(m.nu), self.u)):
            for x, w in zip(own, world):
                x, w = mujoco.mj_id2name(m, kind, x), mujoco.mj_id2name(W, kind, w)
                assert not x or w == p + x, (names[i], x, w)
        self.q, self.v = [], []
        for j in range(m.njnt):
            w = k0["njnt"] + j
            assert m.jnt_type[j] == W.jnt_type[w], names[i]
            free = m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            self.q += [(m.jnt_qposadr[j] + k, W.jnt_qposadr[w] + k) for k in range(7 if free else 1)]
            self.v += [(m.jnt_dofadr[j] + k, W.jnt_dofadr[w] + k) for k in range(6 if free else 1)]
        self.q, self.v = np.array(self.q).T, np.array(self.v).T
        assert m.nq == len(self.q[0]) and m.nv == len(self.v[0]), names[i]
        for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
            getattr(W, f)[body] = getattr(m, f)[1:]
        for f in ("dof_armature", "dof_damping", "dof_frictionloss"):
            getattr(W, f)[self.v[1]] = getattr(m, f)[self.v[0]]
        for f in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "actuator_ctrlrange"):
            getattr(W, f)[self.u] = getattr(m, f)
        self.geoms = [g for g in range(W.ngeom) if W.geom_bodyid[g] in set(body)]
        own = [g for g in range(m.ngeom) if m.geom_bodyid[g] > 0]
        assert len(own) == len(self.geoms), (names[i], len(own), len(self.geoms))
        for f in ("geom_friction", "geom_solref", "geom_solimp", "geom_condim", "geom_priority", "geom_margin", "geom_gap", "geom_contype", "geom_conaffinity"):
            getattr(W, f)[self.geoms] = getattr(m, f)[own]
        self.x, self.y, self.turned = (FACE if i % 2 else 0.0), (i // 2 if FACE else i) * GAP, bool(FACE and i % 2)      # turned: looks the other way

    def move(self, q, v, out):
        """The robot's own frame -> the world (out) or back: half a turn for the one that looks the other way."""
        if self.turned:
            q[:2], v[:2] = -q[:2], -v[:2]
            q[3:7] = [-q[6], -q[5], q[4], q[3]] if out else [q[6], q[5], -q[4], -q[3]]
        return q, v


links = [Link(i, e) for i, e in enumerate(envs)]
for l, e in zip(links, envs):                                   # one floor for all; each robot keeps the grip it has on its own floor
    g = [g for g in range(e.model.ngeom) if e.model.geom_type[g] == PLANE][0]
    W.geom_friction[l.geoms] = np.maximum(W.geom_friction[l.geoms], e.model.geom_friction[g])
floor = [g for g in range(W.ngeom) if W.geom_type[g] == PLANE][0]
F = [[g for g in range(e.model.ngeom) if e.model.geom_type[g] == PLANE][0] for e in envs]
for f in ("geom_friction", "geom_solref", "geom_solimp", "geom_condim", "geom_priority", "geom_contype", "geom_conaffinity"):
    vals = [getattr(e.model, f)[g] for e, g in zip(envs, F)]
    if f == "geom_friction":
        vals = [np.min(vals, axis=0)]
    if any(np.any(v != vals[0]) for v in vals):
        print(f"floor {f} differs between the robots' own simulations: {[np.round(v, 4).tolist() for v in vals]}")
    getattr(W, f)[floor] = vals[0]
for i, l in enumerate(links):                                   # every solid part of a robot can hit every other robot
    for g in l.geoms:
        if W.geom_contype[g] or W.geom_conaffinity[g]:
            W.geom_contype[g] |= 1 << (10 + i)
            W.geom_conaffinity[g] |= sum(1 << (10 + k) for k in range(len(links)) if k != i)
for f in ("timestep", "integrator", "cone", "impratio", "solver", "iterations", "tolerance"):
    vals = [getattr(e.model.opt, f) for e in envs]
    if f == "iterations":
        vals = [max(vals)]
    if len(set(vals)) > 1:
        print(f"option {f} differs between the robots' own simulations: {vals}")
    setattr(W.opt, f, vals[0])
mujoco.mj_setConst(W, mujoco.MjData(W))
D = mujoco.MjData(W)
owner = np.full(W.ngeom, -1)
for i, l in enumerate(links):
    owner[l.geoms] = i

N = len(envs)
obs, t, down, tries, falls, at_x, best = [None] * N, [0] * N, [0] * N, [0] * N, [0] * N, [0.0] * N, [0] * N
touch, last_touch, force = set(), {}, {}                          # force: hardest push so far between two robots, N
real_step, pool, barrier, which = mujoco.mj_step, ThreadPoolExecutor(N), None, {id(e.data): i for i, e in enumerate(envs)}
before = [None] * N


def push_in(i):
    e, l = envs[i], links[i]
    q, v = l.move(e.data.qpos[l.q[0]].copy(), e.data.qvel[l.v[0]].copy(), True)
    q[0] += at_x[i]; q[1] += l.y
    D.qpos[l.q[1]], D.qvel[l.v[1]] = q, v


def read(i):
    l = links[i]
    q, v = D.qpos[l.q[1]].copy(), D.qvel[l.v[1]].copy()
    q[0] -= at_x[i]; q[1] -= l.y
    w = D.qacc_warmstart[l.v[1]].copy()
    if l.turned:
        w[:2] *= -1
    return *l.move(q, v, False), w


def world_step():
    for i in range(N):
        if not down[i]:
            push_in(i)
            D.ctrl[links[i].u] = envs[i].data.ctrl
    for k in range(4):
        if k == 3:
            for i in range(N):
                before[i] = read(i)
        real_step(W, D)
        total = {}
        for c in range(D.ncon):
            a, b = owner[D.contact[c].geom1], owner[D.contact[c].geom2]
            if a >= 0 and b >= 0 and a != b:
                touch.add((min(a, b), max(a, b)))
                f = np.zeros(6)
                mujoco.mj_contactForce(W, D, c, f)
                total[(min(a, b), max(a, b))] = total.get((min(a, b), max(a, b)), 0.0) + float(np.linalg.norm(f[:3]))
        for k2, f in total.items():
            force[k2] = max(force.get(k2, 0.0), f)


def shared_step(m, d, nstep=1):
    """Replaces the robot's own physics step: waits for all robots, the world moves once, each reads its own state back."""
    i = which.get(id(d))
    if i is None:
        return real_step(m, d, nstep=nstep)
    barrier.wait(timeout=20)
    l = links[i]
    d.qpos[l.q[0]], d.qvel[l.v[0]], d.qacc_warmstart[l.v[0]] = before[i]      # like mj_step: positions and contacts from the last substep's start
    mujoco.mj_forward(m, d)
    d.qpos[l.q[0]], d.qvel[l.v[0]], d.qacc_warmstart[l.v[0]] = read(i)
    d.time += nstep * m.opt.timestep


def place(i):
    return np.array([D.qpos[links[i].q[1][0]], D.qpos[links[i].q[1][1]]])


def start(i, x):
    e = envs[i]
    e.init_noise = 0.02
    e.set_command([0, 0, 0], stepping=False)
    obs[i] = e.reset(seed=tries[i])[0]
    e.max_steps, t[i], down[i], at_x[i] = 10 ** 6, 0, 0, x
    tries[i] += 1
    push_in(i)
    D.qacc_warmstart[links[i].v[1]] = 0


def front():
    return float(np.median([place(i)[0] for i in range(N)]))


clock = 0


def tick():
    global barrier, clock
    clock += 1
    for i, e in enumerate(envs):
        if down[i]:
            down[i] += 1
            x = front()
            if FACE:
                continue
            if down[i] > 100 and all(np.linalg.norm(place(k) - [x, links[i].y]) > 0.9 for k in range(N) if k != i):
                start(i, x)
    for i in range(0, N if FACE else 0, 2):                       # a pair starts again together, once no other robot lies in the way
        j = i + 1
        free = all(np.linalg.norm(place(k) - [links[m].x, links[m].y]) > 0.8 for m in (i, j) for k in range(N) if k not in (i, j))
        if (max(down[i], down[j]) > 150 or max(t[i], t[j]) > (WAIT + 20) * 50) and free:
            print(f"{clock / 50:5.1f} s  {names[i]} and {names[j]} start again" + (f" (hardest push {force[(i, j)]:.0f} N)" if (i, j) in force else " (never touched)"), flush=True)
            force.pop((i, j), None); last_touch.pop((i, j), None)
            start(i, links[i].x); start(j, links[j].x)
    for i, e in enumerate(envs):
        if not down[i] and t[i] == int(WAIT * 50):
            e.set_command([V, opt("--side", 0.0), opt("--turn", 0.0)], stepping=True)
    up = [i for i in range(N) if not down[i]]
    touch.clear()
    if up:
        barrier = threading.Barrier(len(up), action=world_step)
        acts = {i: np.array(act(obs[i]), np.float32) for i in up}
        out = dict(zip(up, pool.map(lambda i: envs[i].step(acts[i]), up)))
    else:
        world_step(); out = {}
    for a, b in touch:
        if clock - last_touch.get((a, b), -999) > 100:
            print(f"{clock / 50:5.1f} s  {names[a]} and {names[b]} touch, {force.get((a, b), 0):.0f} N", flush=True)
        last_touch[(a, b)] = clock
    for i, (o, _, term, _, _) in out.items():
        obs[i], t[i] = o, t[i] + 1
        best[i] = max(best[i], t[i])
        if term:
            hit = [names[a + b - i] for (a, b), c in last_touch.items() if i in (a, b) and clock - c < 100]
            print(f"{clock / 50:5.1f} s  {names[i]} fell after {max(0, t[i] / 50 - WAIT):.1f} s of walking" + (f", just after touching {', '.join(hit)}" if hit else ", nobody touched it"), flush=True)
            down[i], falls[i] = 1, falls[i] + 1
    if clock % 3000 == 0:
        print(f"{clock // 3000} min: " + "  ".join(f"{n} {max(0.0, k / 50 - WAIT):.0f} s up, {f} falls" for n, k, f in zip(names, t, falls)), flush=True)


mujoco.mj_step = shared_step
for i in range(N):
    start(i, links[i].x)
print(f"{args[0]}, speed {V:g}, one world, " + (f"{FACE:g} m apart, face to face: " if FACE else f"{GAP:g} m apart: ") + ", ".join(names), flush=True)
if "--picture" in args:                                         # no window: one picture, --seconds into the walk
    from PIL import Image
    for _ in range(int((WAIT + SECONDS) * 50)):
        tick()
    W.vis.global_.offwidth, W.vis.global_.offheight = 1600, 900
    cam, o, r = mujoco.MjvCamera(), mujoco.MjvOption(), mujoco.Renderer(W, 900, 1600)
    cam.lookat[:], cam.distance, cam.elevation, cam.azimuth = [FACE / 2, (N / 2 - 1) * GAP / 2, 0.6], 2.6 + 1.6 * N / 2, -10 - 2 * N, 90 if N == 2 else 125
    o.sitegroup[:] = 0
    r.update_scene(D, cam, o)
    Image.fromarray(r.render()).save(args[args.index("--picture") + 1])
    pool.shutdown(); sys.exit("picture saved")
if SECONDS:                                                     # no window
    t0 = time.time()
    for _ in range(int((WAIT + SECONDS) * 50)):
        tick()
    for i in range(N):
        x, y = place(i)
        print(f"  {names[i]:7s} falls {falls[i]}, longest walk {max(0, best[i] / 50 - WAIT):.0f} s, now at x {x:.2f} m, {y - links[i].y:+.2f} m from its lane, steps {envs[i]._steps_made}/{envs[i]._steps_asked}")
    print(f"  {1000 * (time.time() - t0) / clock:.0f} ms per frame (real time needs 20)")
    pool.shutdown()
    sys.exit()
import mujoco.viewer
with mujoco.viewer.launch_passive(W, D) as v:
    v.cam.lookat[:], v.cam.distance, v.cam.elevation, v.cam.azimuth = [0.6, (N - 1) * GAP / 2, 0.7], 1.25 * N + 0.5, -10, 168
    if FACE:                                                    # from the side
        v.cam.lookat[:], v.cam.distance, v.cam.elevation, v.cam.azimuth = [FACE / 2, (N / 2 - 1) * GAP / 2, 0.6], 2.6 + 1.6 * N / 2, -10 - 2 * N, 90 if N == 2 else 125
    v.opt.sitegroup[:] = 0
    v.sync()
    was, n, busy = front(), 0, 0.0
    while v.is_running():
        t0 = time.time()
        with v.lock():
            tick()
        if not FACE and front() - was > 3.0:
            v.cam.lookat[0], was = v.cam.lookat[0] + 3.0, was + 3.0
        v.sync(state_only=True)
        n, busy = n + 1, busy + time.time() - t0
        if n == 100:
            print(f"speed check: {busy / n * 1000:.0f} ms per frame (real time needs 20 or less)", flush=True)
        time.sleep(max(0.0, 0.02 - (time.time() - t0)))
pool.shutdown()
