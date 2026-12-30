"""Gymnasium env: keep Asimov 1 standing in place, recovering from random pushes.

Policy: 50 Hz, outputs residual joint targets for legs + waist (13 joints) on top
of the stand pose. PD position actuators (in scene_stand.xml) track the targets.
Arms and neck are held at their default angles by PD only.
"""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

import scene

ACTION_SCALE = 0.25   # rad per unit action
PRIV_DIM = 8          # privileged body-info vector (RMA teacher only)
FRAME_SKIP = 4        # 0.005 s physics * 4 = 50 Hz control
DT_CTRL = 0.005 * FRAME_SKIP   # control step, s
EP_SECONDS = 20.0


def load_model():
    if not scene.SCENE_XML.exists():
        spec, _ = scene.build_model()
        scene.SCENE_XML.write_text(spec.to_xml())
    return mujoco.MjModel.from_xml_path(str(scene.SCENE_XML))


def limit_vector(action_limit, joint_limits=None):
    """Per-policy-joint action limit (units of ACTION_SCALE rad)."""
    vec = np.full(len(scene.POLICY_JOINTS), float(action_limit), dtype=np.float32)
    for key, lim in (joint_limits or {}).items():
        for i, j in enumerate(scene.POLICY_JOINTS):
            if key in j:
                vec[i] = float(lim)
    return vec


def fix_joint_limits(m):
    """§5.85 The generated bodies were compiled with joint limits in radians read as degrees (57.3x too small: knee 0-2.4
    deg instead of 0-137), so their legs were almost locked. Where a joint's limit is exactly its motor's range / 57.3,
    put the motor's range back. Real robots don't match and are never touched. Returns the number of joints fixed."""
    n = 0
    for a in range(m.nu):
        j = m.actuator_trnid[a, 0]
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.jnt_limited[j] and np.any(m.actuator_ctrlrange[a]):
            if np.allclose(np.degrees(m.jnt_range[j]), m.actuator_ctrlrange[a], atol=0.1):
                m.jnt_range[j] = np.degrees(m.jnt_range[j])
                n += 1
    return n


class AsimovStandEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, push_prob=0.01, push_speed=0.6, init_noise=0.05, render_mode=None,
                 task="stand", action_limit=1.0, robot="asimov", randomize=None, history=1,
                 joint_limits=None,
                 history_stride=1, feel=False, priv=False):
        """task="stand": stay put (v1/v2). task="recover": allowed and rewarded to step
        when a push makes standing still impossible, then settle back to the stand pose.
        action_limit: actions live in [-limit, limit] (x ACTION_SCALE rad).
        history: observation = current frame followed by the previous history-1 frames
        (newest first), so the policy can infer the body from recent motion.
        history_stride: control steps between stored frames (stride 2 x 13 frames = 0.5 s).
        feel: add "muscle feeling" to each frame: motor effort (torque, x0.02 per Nm) and
        tracking error (commanded - actual angle) for the 13 policy joints."""
        self.history, self.history_stride, self.feel = int(history), int(history_stride), bool(feel)
        # priv: append PRIVILEGED body info (8 numbers, see _privileged) to each frame.
        # Only for training an RMA teacher; it is always also returned in info["priv"].
        self.priv = bool(priv)
        self.quiet_frac = 0.0     # share of episodes with no pushes at all (set_quiet_frac; recover3 training)
        self.yaw_still_w = 0.5    # recover5/6 stand-still penalty per rad/s of turning (set_yaw_still)
        self.bad_start = 0.0      # share of episodes that START in a bad stance (twisted/wide/staggered)
        self.bad_wide_max = 0.25  # max extra hip roll (rad) for bad starts
        self.bad_flat = False     # bad starts: tilt the ankles back so the wide feet sit flat (set_bad_start)
        self.step_wrong = 0.0     # recover7: how clearly the stance is wrong (0..1), frees corrective steps
        self._pool = None         # body variants (set_variants): a new body each episode
        self.ep_seconds = EP_SECONDS
        self.body_pool = None     # round 3: pre-built body pool on disk (set_body_pool)
        self.beta = {}            # per-base curriculum: largest difficulty d drawn (set_beta)
        self.mid_change_p = 0.0   # per-step chance the hidden body parameters change mid-episode
        self.push_by_height = False   # scale push speed by sqrt(height / 0.75) (small robots, smaller shoves)
        self.body_name, self.body_d, self.body_var = robot, 0.0, {}
        self.var_kp, self.var_tq = 1.0, 1.0
        self.w_width = 1.0        # posture weight multipliers (set_posture_weights)
        self.w_toe = 1.0
        self.w_twist = 1.0
        self.w_slide = 0.0        # feet fix (round 3): linear penalty per m/s of a foot sliding on the floor (always on)
        self.push_calm, self._base_now = {}, robot   # set_push_calm (§5.55)
        self.flat_w = 0.5
        self.cmd_scale_on = False     # set_cmd_scale (§5.64): command range scaled by motor softness
        self.angle_language = False   # set_angle_language (§5.60): joint angles seen as absolute, straight = 180 deg
        self.foot_level = 0.0     # set_foot_level (§5.59): gain of the built-in foot-levelling; 0 = off
        self.w_up, self.w_quiet = 0.3, 2.5   # set_stand_weights (§5.58): plain "being up" pay and quiet-standing pay
        self.flat_sigma = 0.0     # set_flat_feet (§5.57): sole tilt scale (rad) for the flat-feet factor; 0 = off
        self.knee_min, self.knee_w = 0.0, 0.0   # --knee-bend (§5.54): quiet pay needs knees bent >= knee_min rad
        self.w_spread = 0.0       # feet fix: penalty per m of stance width/stagger error beyond 3 cm (after the push grace)
        self.w_com, self.com_sigma2 = 0.0, 0.003   # capture point over the feet (set_com_weight)
        self._com_ref = np.zeros(2)
        self.harness = {}         # training aid: base robot -> support strength 0..1 (set_harness); policy never sees it
        self.h_s = 0.0            # this episode's harness strength
        self.h_now = 0.0          # strength applied right now (§5.82)
        self.step_motion = False  # §5.83 built-in step table (set_step_motion)
        self.weight_first, self._hold, self._hold_t = False, 0, 0.0   # §5.88 weight first, then lift
        self.walk_table, self._amp, self._v_avg = False, 0.0, np.zeros(3)   # §5.97 the table also walks
        self.land_wide, self._out, self._stand_w = 0.0, np.zeros(2), 0.0   # §5.95 land the lifted foot at stand width
        self.shift_roll, self._roll = False, 0.0   # §5.93 the step table also shifts the weight (roll)
        self.side_land, self.side_gain = False, 1.0      # §5.117 sideways: land-wide knows the asked step; size of the formula's sideways step
        self.step_w, self._stp = 0.0, [None, None]       # §5.118 pay for each step while the foot is in the air
        self.feet_w = 0.0                                # §5.116 cost: feet wider apart than the stand pose while walking
        self.dir_mix = np.array([0.35, 0.55, 0.75, 0.9, 1.0])
        self.walk_dirs, self._amp2 = False, np.zeros(2)  # §5.115 commands and pay in all directions; sideways and turn speed of the step table now
        self.straight, self._v_slow = 0.0, np.zeros(3)   # §5.113 pay for keeping the heading (and not sliding sideways) while walking
        self.hold_speed = False   # §5.111 speed pay also for asked speed 0, and it keeps falling when moving the wrong way
        self.alone_p, self._alone, self._go_at = 0.0, False, -1   # §5.110 share of the episodes with no support that start from standing
        self.walk_back = 0.0      # §5.109 share of the walking commands that go backward (at most half the forward speed)
        self.formula = 1.0        # §5.108 share of the step table's joint moves that is applied; the policy does the rest
        self.catch, self._cap, self._ve = 0.0, np.zeros(2), np.zeros(2)   # §5.107 step toward the fall
        self.wait_free = False    # §5.93 waiting earns (almost) nothing
        self.fall_pen_step = None # §5.93 cost of a fall while stepping (None = the same as standing)
        self.own_shift = False    # §5.91 the harness does not push sideways while the robot waits for its weight shift
        self.task = task
        # Per-joint action range: joint_limits maps a joint-name keyword to its own limit, e.g.
        # {"hip_yaw": 3.0, "knee": 3.0}; other joints use action_limit. self.action_limit is a
        # global cap the curriculum can lower temporarily (effective clip = min(per-joint, cap)).
        self.limit_vec = limit_vector(action_limit, joint_limits)
        self.action_limit = float(self.limit_vec.max())
        # randomize: None/False = exact model; dict of +/- fractions, e.g.
        # {"mass": 0.15, "friction": 0.4, "kp": 0.15, "torque": 0.15}. Hidden from the policy.
        self.randomize = randomize or None
        self.push_prob, self.push_speed, self.init_noise = push_prob, push_speed, init_noise
        n = len(scene.POLICY_JOINTS)
        self.sign = np.ones(n)                 # canonical -> raw joint sign (all +1 for Asimov)
        self.descriptor = np.zeros(0, np.float32)  # body description appended to obs (multi-body env)
        if robot == "asimov":
            self._bind(load_model())
        else:  # other body, mapped onto Asimov's joint convention (see robots.py)
            from robots import load_robots
            r = load_robots(("asimov", robot))[robot]
            self.sign = r.sign.copy()
            self._bind(r.model, joint_map=r.joint_map, foot_bodies=r.foot_bodies)
        self.robot = robot
        self.action_space = gym.spaces.Box(-self.limit_vec, self.limit_vec, dtype=np.float32)
        self.frame_dim = (3 + 3 + 3 + 1 + n + n + n + len(self.descriptor) + (2 * n if self.feel else 0)
                          + (PRIV_DIM if self.priv else 0))
        obs_dim = self.frame_dim * self.history
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.render_mode = render_mode
        self._renderer = None

    def _bind(self, model, data=None, joint_map=None, foot_bodies=("left_ankle_roll_link", "right_ankle_roll_link")):
        """Point the env at a (possibly different) robot model.
        joint_map: raw joint name per canonical policy joint; None where the robot lacks it."""
        self.model = m = model
        self.data = data if data is not None else mujoco.MjData(m)
        self._jmap, self._feet = joint_map, foot_bodies
        self.key = m.key("stand")
        self.q_default = self.key.qpos.copy()
        self.ctrl_default = self.key.ctrl.copy()
        self.pelvis_z0 = self.q_default[2]
        jmap = joint_map or list(scene.POLICY_JOINTS)
        self.valid = np.array([j is not None for j in jmap], dtype=float)  # 0 = joint missing on this body
        self.pol_act = np.array([m.actuator(j.replace("_joint", "")).id if j else 0 for j in jmap])
        self.pol_qadr = np.array([m.joint(j).qposadr[0] if j else 0 for j in jmap])
        self.pol_vadr = np.array([m.joint(j).dofadr[0] if j else 0 for j in jmap])
        self._act_idx = self.pol_act[self.valid > 0]
        self.pol_lo = m.actuator_ctrlrange[self.pol_act, 0]
        self.pol_hi = m.actuator_ctrlrange[self.pol_act, 1]
        self.max_steps = int(getattr(self, "ep_seconds", EP_SECONDS) / (m.opt.timestep * FRAME_SKIP))
        self.floor_id = m.geom("floor").id
        self.foot_geoms = [
            {m.geom(f"{s}_foot{i}_collision").id for i in range(1, 5)} for s in ("left", "right")
        ]
        self.foot_bodies = [m.body(b).id for b in foot_bodies]
        if getattr(self, "body_setup", False):
            self._stiff_floor()
        self._nominal = dict(mass=m.body_mass.copy(), inertia=m.body_inertia.copy(),
                             friction=m.geom_friction.copy(), gain=m.actuator_gainprm.copy(),
                             bias=m.actuator_biasprm.copy(), force=m.actuator_forcerange.copy(),
                             frictionloss=m.dof_frictionloss.copy(), ipos=m.body_ipos.copy(),
                             solref=m.geom_solref.copy(), opt=(m.opt.solver, m.opt.cone, m.opt.integrator))
        self._renderer = None

    # §5.101 BODY SETUP, the same three rules for every robot (causes: §5.100). 1) MOTORS: no policy joint softer than 0.7 x
    # Asimov's in body units (kp / (M g L), kd / (M g L sqrt(L / g))); stiffer ones and every torque limit stay as they are.
    # 2) STANCE: feet at most 0.40 x the pelvis height apart sideways (hips roll in, ankles back, soles stay flat).
    # 3) WEIGHT SHIFT: its limit follows the stance, 2.1 x the roll that puts the pelvis over one foot (half the feet's distance /
    # a leg of 0.9 L), between 12 and 25 deg, instead of 12 for all; it still stops as soon as the weight is over the foot.
    STIFF_FLOOR = 0.7
    STIFF_REF = {"hip_pitch": (0.693, 0.0919), "hip_roll": (0.693, 0.0919), "hip_yaw": (0.370, 0.0551), "knee": (0.924, 0.1102),
                 "ankle_pitch": (0.462, 0.0735), "ankle_roll": (0.231, 0.0367), "waist_yaw": (0.370, 0.0551)}
    MAX_WIDTH = 0.40

    def set_body_setup(self, on=True):
        self.body_setup = bool(on)
        if on:
            self._stiff_floor()                # the body bound now; later ones get it when they are loaded
            self._nominal["gain"], self._nominal["bias"] = self.model.actuator_gainprm.copy(), self.model.actuator_biasprm.copy()

    def _stiff_floor(self):
        m = self.model
        MgL = m.body_mass[1:].sum() * 9.81 * self.pelvis_z0
        T = np.sqrt(self.pelvis_z0 / 9.81)
        for j, a, ok in zip(scene.POLICY_JOINTS, self.pol_act, self.valid):
            if ok:
                kp, kd = self.STIFF_REF[j.replace("left_", "").replace("right_", "").replace("_joint", "")]
                k = max(m.actuator_gainprm[a, 0], self.STIFF_FLOOR * kp * MgL)
                m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1] = k, -k
                m.actuator_biasprm[a, 2] = -max(-m.actuator_biasprm[a, 2], np.sqrt(self.STIFF_FLOOR) * kd * MgL * T)

    def _randomize_body(self, rng):
        """New hidden body variation each episode (masses, friction, motor strength)."""
        m, nom, r = self.model, self._nominal, self.randomize
        e = getattr(self, "_ease", 1.0)                       # Apollo ladder: 0 = exact body
        u = lambda frac, size=None: rng.uniform(1 - e * frac, 1 + e * frac, size)
        k = u(r.get("mass", 0), m.nbody)                       # per-link mass scale
        m.body_mass[:] = nom["mass"] * k
        m.body_inertia[:] = nom["inertia"] * k[:, None]
        m.geom_friction[:] = nom["friction"]
        m.geom_friction[:, 0] = nom["friction"][:, 0] * u(r.get("friction", 0))
        kp = u(r.get("kp", 0), m.nu)                            # per-motor stiffness scale
        m.actuator_gainprm[:] = nom["gain"]
        m.actuator_biasprm[:] = nom["bias"]
        m.actuator_gainprm[:, 0] = nom["gain"][:, 0] * kp
        m.actuator_biasprm[:, 1] = nom["bias"][:, 1] * kp
        m.actuator_biasprm[:, 2] = nom["bias"][:, 2] * u(r.get("kp", 0), m.nu)
        m.actuator_forcerange[:] = nom["force"] * u(r.get("torque", 0), m.nu)[:, None]

    def set_action_limit(self, limit):
        """Curriculum hook: widen the usable action range gradually (action_space stays at the max)."""
        self.action_limit = float(limit)

    def set_push(self, push_prob, push_speed):
        """Called by the training curriculum to make pushes harder over time."""
        self.push_prob, self.push_speed = push_prob, push_speed

    # ---- helpers -------------------------------------------------------
    def _gravity_in_base(self):
        R = self.data.xmat[1].reshape(3, 3)  # pelvis body rotation (world <- body)
        return R.T @ np.array([0.0, 0.0, -1.0])

    def _foot_contacts(self):
        c = [False, False]
        for k in range(self.data.ncon):
            con = self.data.contact[k]
            g = con.geom2 if con.geom1 == self.floor_id else con.geom1 if con.geom2 == self.floor_id else None
            if g is None:
                continue
            for side in (0, 1):
                if g in self.foot_geoms[side]:
                    c[side] = True
        return np.array(c)

    def _obs(self, reset=False):
        f = self._frame()
        if self.history == 1:
            return f
        span = (self.history - 1) * self.history_stride + 1   # frames kept, newest first
        if reset:
            self._hist = [f] * span
        else:
            self._hist = [f] + self._hist[:span - 1]
        return np.concatenate(self._hist[::self.history_stride])

    def _frame(self):
        f = self._frame_true()
        rl = getattr(self, "_rl", None)
        if rl:                                             # imperfect data (set_reality)
            rng, n, v = self.np_random, len(self.valid), self.valid
            f[0:3] += rng.normal(0, 0.02 * rl["noise"], 3)
            f[3:6] += rng.normal(0, 0.05 * rl["noise"], 3) * 0.25
            f[6:9] += rl["v_bias"] + rng.normal(0, 0.1 * rl["vel"], 3)
            f[9] += rl["h_bias"] + rng.normal(0, 0.01 * rl["vel"])
            f[10:10 + n] += v * rng.normal(0, 0.01 * rl["noise"], n)
            f[10 + n:10 + 2 * n] += v * rng.normal(0, 0.2 * rl["noise"], n) * 0.05
            if self.feel:
                f[10 + 3 * n:10 + 4 * n] *= 1 + rng.normal(0, 0.05 * rl["noise"], n)
        return f

    def _frame_true(self):
        d = self.data
        R = d.xmat[1].reshape(3, 3)
        lin_vel = R.T @ d.qvel[0:3]
        ang_vel = d.qvel[3:6]  # free-joint angular velocity is in the body frame
        return np.concatenate([
            self._gravity_in_base(),
            ang_vel * 0.25,
            lin_vel,
            [d.qpos[2] - self.pelvis_z0],
            (self.valid * (self.sign * d.qpos[self.pol_qadr] / np.pi + 1.0) if self.angle_language   # 1.0 = 180 deg
             else self.valid * self.sign * (d.qpos[self.pol_qadr] - self.q_default[self.pol_qadr])),
            self.valid * self.sign * d.qvel[self.pol_vadr] * 0.05,
            self.last_action,
            self.descriptor,
            self._feel() if self.feel else [],
            self._priv if self.priv else [],
            self.cmd * 4.0 if getattr(self, "walk", None) else [],   # §5.77 walking command (body units, x4 ~ O(1))
            self._clock() if getattr(self, "walk", None) and self.walk.get("clock") else [],   # §5.78 stepping rhythm
        ]).astype(np.float32)

    def _privileged(self):
        """Body facts a real robot is never told (used only to train an RMA teacher):
        stand height, total mass, has-ankle-roll, foot half-width, and this episode's
        randomization scales (mass, friction, motor kp, torque limit). Roughly centred on 0."""
        m, nom = self.model, self._nominal
        foot_y = max(abs(m.geom_pos[g][1]) for side in self.foot_geoms for g in side)
        ankle_roll = self.valid[[scene.POLICY_JOINTS.index("left_ankle_roll_joint"),
                                 scene.POLICY_JOINTS.index("right_ankle_roll_joint")]].mean()
        act = self._act_idx
        return np.array([
            self.pelvis_z0 / 0.8 - 1.0,
            nom["mass"].sum() / 40.0 - 1.0,
            ankle_roll - 0.5,
            foot_y / 0.02 - 1.0,
            m.body_mass.sum() / nom["mass"].sum() - 1.0,
            m.geom_friction[self.floor_id, 0] / nom["friction"][self.floor_id, 0] - 1.0,
            (m.actuator_gainprm[act, 0] / nom["gain"][act, 0]).mean() * self.var_kp - 1.0,
            (m.actuator_forcerange[act, 1] / np.maximum(nom["force"][act, 1], 1e-6)).mean() * self.var_tq - 1.0,
        ], dtype=np.float32) * 4.0

    def _feel(self):
        d, vs = self.data, self.valid * self.sign
        torque = d.actuator_force[self.pol_act] * 0.02                     # ~[-1,1] for 50 Nm
        err = d.ctrl[self.pol_act] - d.qpos[self.pol_qadr]                 # where it was told vs where it is
        return np.concatenate([vs * torque, vs * err * 5.0])

    # ---- gym API -------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        if self.body_pool:
            self._pick_pool_body(rng)
        elif self._pool:
            self._use_body(self._pool[rng.integers(len(self._pool))])
        m, d = self.model, self.data    # after the body switch (before 2026-12-04 this reset the OLD body)
        base_now = self.body_var.get("base", self.robot) if self.body_var else self.robot
        self._ease = float(getattr(self, "ladder", {}).get(base_now, 1.0))
        self._base_now = base_now
        self._lvl_off = None                     # foot-levelling offsets start at 0 each episode (§5.59)
        if self.randomize:
            self._randomize_body(rng)
        self._apply_reality(rng, base_now)
        self._apply_stance(base_now)
        self._priv = self._privileged()
        mujoco.mj_resetDataKeyframe(m, d, self.key.id)
        d.xfrc_applied[:] = 0.0
        self.h_s = float(self.harness.get(self.body_var.get("base", self.robot) if self.body_var else self.robot, 0.0))
        self._alone, self._go_at = bool(self.alone_p) and rng.random() < self.alone_p, -1
        if self._alone:                          # §5.110 no support: stand 1-2 s, then the first step (what the tests do)
            self.h_s, self._go_at = 0.0, int(rng.integers(50, 101))
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        self._stand_w = self._foot_width()       # §5.95 feet this far apart sideways in the stand pose
        if getattr(self, "body_setup", False):   # §5.101 rule 3
            self.SHIFT_MAX = float(np.clip(2.1 * 0.5 * self._stand_w / (0.9 * self.pelvis_z0), np.radians(12.0), np.radians(25.0)))
        self._com_ref = self._com_offset()       # CoM vs feet in the stand pose (feet origins aren't sole centres)
        if self.bad_start:                       # proper-stance reference, before any perturbation
            stance_ref = self._stance()
        d.qpos[self.pol_qadr] += rng.uniform(-self.init_noise, self.init_noise, len(self.pol_qadr))
        self.started_bad = bool(self.bad_start) and rng.random() < self.bad_start * self._ease
        if self.started_bad:
            self._apply_bad_stance(rng)
        d.qvel[0:2] = rng.uniform(-0.1, 0.1, 2)
        d.qvel[3:6] = rng.uniform(-0.2, 0.2, 3)
        d.ctrl[:] = self.ctrl_default
        mujoco.mj_forward(m, d)
        self.last_action = np.zeros(self.action_space.shape, np.float32)
        self.steps = 0
        self.air_time = np.zeros(2)
        self.lift_err = np.zeros(2)
        self.push_log = []
        # draw only when enabled, so evaluation seeds (push sequences) stay identical to earlier runs
        self.quiet = bool(self.quiet_frac) and self.np_random.random() < self.quiet_frac
        self.home_xy = d.qpos[0:2].copy()
        self.last_push_step = -10_000
        self._stance0 = stance_ref if self.bad_start else self._stance()
        self.foot_pos = np.array([d.xpos[b][:2].copy() for b in self.foot_bodies])
        # behaviour tracking (observation only; no effect on reward or physics)
        self._bh = dict(slide=0.0, max_tilt=0.0, yaw0=self._yaw(), fp=self.foot_pos.copy(), one_foot=0, lifts=0,
                        jit=0.0, prev_a=None, c=self._foot_contacts(), first_lift=None)
        self._steps_asked = self._steps_made = 0         # §5.81 step score of this episode
        self._sw_prev, self._sw_done = np.zeros(2, bool), np.zeros(2, bool)
        if self.weight_first:                            # every episode starts with the weight shift
            self.phase, self._hold, self._hold_t = 0.0, 0, 0.0
        self._roll, self._out = 0.0, np.zeros(2)
        self._cap, self._ve = np.zeros(2), np.zeros(2)
        self._amp, self._v_avg, self._v_slow = 0.0, np.zeros(3), np.zeros(3)
        self._amp2 = np.zeros(2)
        self._mv_t, self._cmd_t, self._cmd_was, self._spd = 0, 0, None, [0.0, 0.0]            # §5.97 ticks told to step / walk; speed reached, speed asked
        if getattr(self, "walk", None):
            self._sample_command()
            if self._alone and not self.walk.get("fixed"):
                self.cmd, self.stepping = np.zeros(3), False
            self._air_before = np.zeros(2)
            self._last_walk_act = np.zeros(13)
        self._foot_z0 = np.array([d.xpos[b][2] for b in self.foot_bodies])   # §5.79 feet on the floor (start)
        self.h_now, self._h_hold = self._harness_wanted(), 0.0
        if self.h_s > 0:
            self._measure_harness_inertia()
        return self._obs(reset=True), {"priv": self._priv, "cpriv": self._critic_priv(), "props": self.body_props()}

    def step(self, action):
        m, d = self.model, self.data
        clip = np.minimum(self.limit_vec, self.action_limit)
        action = np.clip(action, -clip, clip).astype(np.float32)
        target = self.ctrl_default.copy()
        span = ACTION_SCALE * action * (self._cmd_scale() if self.cmd_scale_on else 1.0)
        if self.step_motion:                              # §5.83 the step table moves the legs, the policy adds to it
            span = span + self.step_table()
        new = np.clip(self.q_default[self.pol_qadr] + self.sign * span, self.pol_lo, self.pol_hi)
        target[self._act_idx] = new[self.valid > 0]   # actions for joints this body lacks are ignored
        if self.foot_level:
            target = self._level_feet(target)
        if getattr(self, "_delay", 0):                    # imperfect data: command arrives 20-40 ms late
            self._dq.append(target)
            target = self._dq.pop(0) if len(self._dq) > self._delay else self.ctrl_default.copy()
        d.ctrl[:] = target

        # random push: instantaneous horizontal velocity kick to the pelvis
        calm = self.push_calm.get(self._base_now)       # §5.55: (s before the first shove, min s between shoves)
        calm_ok = calm is None or (self.steps * DT_CTRL >= calm[0] and (self.steps - self.last_push_step) * DT_CTRL >= calm[1])
        if self.push_prob > 0 and calm_ok and self.np_random.random() < self.push_prob * self._ease and not self.quiet:
            ang = self.np_random.uniform(0, 2 * np.pi)
            dv = self.push_speed * self.np_random.uniform(0.3, 1.0) * np.array([np.cos(ang), np.sin(ang)])
            if self.push_by_height:
                dv *= np.sqrt(self.pelvis_z0 / 0.75)
            d.qvel[0:2] += dv
            self.push_log.append((self.steps, dv.copy()))   # for analysis (fall_study.py); no effect on training
            self.last_push_step = self.steps

        if self.mid_change_p and self.randomize and self.np_random.random() < self.mid_change_p * self._ease:
            self._randomize_body(self.np_random)      # the body changes mid-episode (mass, friction, motors)
            self._reality_model()
            self._priv = self._privileged()
        if self.h_s > 0:                               # §5.82 support only while told to step / walk
            want = self._harness_wanted()
            if want > 0:
                self._h_hold = 0.0                     # seconds held since the step command ended (-1 = letting go)
            elif self.h_now > 0 and self._h_hold >= 0:
                if self._h_hold < 2.0 and not self._settled():
                    want, self._h_hold = self.h_s, self._h_hold + DT_CTRL     # still leaning / foot up: keep holding
                else:
                    self._h_hold = -1.0
            self.h_now += float(np.clip(want - self.h_now, -self.h_s * DT_CTRL / 1.0, self.h_s * DT_CTRL / 0.5))
            if self.h_now < 1e-6:
                self.h_now = 0.0
                d.xfrc_applied[1, :] = 0.0
        if self.h_now > 0:                             # harness force recomputed every physics substep (stable)
            for _ in range(FRAME_SKIP):
                self._apply_harness()
                mujoco.mj_step(m, d)
        else:
            mujoco.mj_step(m, d, nstep=FRAME_SKIP)
        self.steps += 1
        if getattr(self, "walk", None):
            if self.steps % self.walk["resample"] == 0 or self.steps == self._go_at:
                self._sample_command(go=self.steps == self._go_at)               # §5.77: a new command every resample_s
            if self._moving() and self.weight_first:
                self._advance_phase()
            elif self._moving():                     # §5.78: the rhythm runs while walking
                self.phase = (self.phase + DT_CTRL / (self.STRIDE_T * np.sqrt(max(self.pelvis_z0, 0.05) / 9.81))) % 1.0
            else:
                self.phase, self._hold, self._hold_t = 0.0, 0, 0.0
            self._update_shift()
            if self.walk_table:
                self._update_walk()

        g = self._gravity_in_base()
        tilt2 = g[0] ** 2 + g[1] ** 2
        dz = d.qpos[2] - self.pelvis_z0
        pose_err = self.valid * (d.qpos[self.pol_qadr] - self.q_default[self.pol_qadr])
        jvel = self.valid * d.qvel[self.pol_vadr]
        torque = self.valid * d.actuator_force[self.pol_act]

        if self.task == "stand":
            reward = (
                1.0                                            # alive
                + 1.0 * np.exp(-tilt2 / 0.01)                  # upright torso
                + 1.0 * np.exp(-dz ** 2 / 0.001)               # pelvis at stand height
                + 0.5 * np.exp(-np.sum(pose_err ** 2) / 0.1)   # stay near stand pose
                + 0.5 * np.exp(-np.sum(d.qvel[0:2] ** 2) / 0.05)  # don't drift
                - 0.05 * np.sum((action - self.last_action) ** 2)  # smooth actions
                - 1e-4 * np.sum(jvel ** 2)
                - 1e-5 * np.sum(torque ** 2)
            )
        else:
            reward = self._recover_reward(tilt2, dz, pose_err, jvel, torque, action)
        self.last_action = action

        fell = d.qpos[2] < 0.645 * self.pelvis_z0 or g[2] > -0.6  # pelvis low or tilted > ~53 deg
        blown = not (np.isfinite(d.qvel).all() and np.isfinite(reward)) or float(np.max(np.abs(d.qvel))) > 100.0
        if blown:                                # simulation exploded: count it as a fall, never a huge reward (§5.45)
            fell, reward = True, 0.0
        if fell:
            stepping = self.fall_pen_step is not None and getattr(self, "walk", None) and self._moving()
            reward -= self.fall_pen_step if stepping else getattr(self, "fall_pen", 50.0)
        truncated = self.steps >= self.max_steps
        self._track_behaviour(g)
        info_bh = {"behaviour": self._behaviour_summary(fell)} if (fell or truncated) else {}
        obs = self._obs()
        if blown:
            obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
        return obs, float(reward), bool(fell), bool(truncated), {**info_bh, "fell": fell, "priv": self._priv,
                                                                       "since_push": self.steps - self.last_push_step,
                                                                       "body": self.body_name, "base": self.body_var.get("base", self.robot), "harness": self.h_s, "alone": self._alone,
                                                                       "step_score": self._steps_made / self._steps_asked if self._steps_asked >= 2 else None,
                                                                       "walk_ok": None if not self.walk_table or self._mv_t * DT_CTRL < 3.0 and not (fell and self._moving()) else float(not (fell and self._moving())),
                                                                       "speed_score": self._spd[0] / self._spd[1] if self._spd[1] > 0 else None,
                                                                       "d": self.body_d, "props": self.body_props()}

    def _recover_reward(self, tilt2, dz, pose_err, jvel, torque, action):
        """Stand still when calm; when pushed hard, take real steps to stay up, then settle."""
        d = self.data
        dt = self.model.opt.timestep * FRAME_SKIP
        speed2 = np.sum(d.qvel[0:2] ** 2)
        calm = np.exp(-speed2 / 0.04)          # ~1 when still, ~0 when moving > 0.3 m/s
        disturbed = 1.0 - calm

        contact = self._foot_contacts()
        foot_pos = np.array([d.xpos[b][:2] for b in self.foot_bodies])
        foot_speed2 = np.sum(((foot_pos - self.foot_pos) / dt) ** 2, axis=1)
        self.foot_pos = foot_pos.copy()

        # step reward: when a foot lands after a real swing (> 0.15 s in the air)
        first_contact = contact & (self.air_time > 0)
        self._air_before = self.air_time.copy()
        step_rew = np.sum(first_contact * np.clip(self.air_time - 0.15, -0.15, 0.3))
        corrective = (self._corrective_step_terms(contact, first_contact)
                      if self.task in ("recover7", "recover8", "recover9") else 0.0)
        self.air_time = np.where(contact, 0.0, self.air_time + dt)
        if getattr(self, "walk", None) and self._moving() and (self.walk_table or not np.any(np.abs(self.cmd) > 1e-6)):
            return self._step_reward(tilt2, dz, contact, foot_speed2, action)
        if getattr(self, "walk", None) and np.any(np.abs(self.cmd) > 1e-6):
            return self._walk_reward(tilt2, dz, contact, first_contact, air_before=self._air_before, foot_speed2=foot_speed2,
                                     action=action)
        if self.task in ("recover8", "recover9"):
            return self._proper_stand_reward(tilt2, dz, pose_err, jvel, torque, action, contact, foot_speed2,
                                             step_rew, corrective, speed2)

        extra = (self._torque_aware_terms(torque, dz, disturbed) if self.task == "recover2"
                 else self._posture_terms(calm) if self.task == "recover3"
                 else self._posture_terms(calm, gradual=True) if self.task == "recover4"
                 else self._posture_v3_terms(contact) if self.task == "recover5"
                 else self._posture_v3_terms(contact) + self._untwist_terms() if self.task in ("recover6", "recover7")
                 else 0.0)
        feet_fix = 0.0
        if self.w_slide or self.w_spread:
            slide = float(np.sum(contact * np.sqrt(foot_speed2)))
            st, st0 = self._stance(), self._stance0
            spread = max(abs(st[0] - st0[0]) + abs(st[1] - st0[1]) - 0.03, 0.0)
            settled = np.clip((self.steps - self.last_push_step - 50) / 50.0, 0.0, 1.0)
            feet_fix = -self.w_slide * slide - self.w_spread * settled * spread
        if self.w_com:
            feet_fix += self.w_com * self._capture_reward()
        return feet_fix + extra + corrective + (
            1.0                                                   # alive
            + 1.0 * np.exp(-tilt2 / 0.02)                         # upright torso
            + 0.5 * np.exp(-dz ** 2 / 0.002)                      # pelvis near stand height
            + calm * 0.5 * np.exp(-np.sum(pose_err ** 2) / 0.1)   # back to stand pose once settled
            + 0.5 * calm                                          # reward being settled
            + 3.0 * disturbed * step_rew                          # step when it's needed
            - 0.5 * np.sum(contact * foot_speed2)                 # no sliding feet
            - 1.0 * float(not contact.any())                      # no hopping (both feet up)
            - 0.3 * calm * (1.0 - self.step_wrong) * float(not contact.all())   # no marching in place when calm
            - 0.05 * np.sum((action - self.last_action) ** 2)
            - 1e-4 * np.sum(jvel ** 2)
            - 1e-5 * np.sum(torque ** 2)
        )

    def _proper_stand_reward(self, tilt2, dz, pose_err, jvel, torque, action, contact, foot_speed2, step_rew,
                             corrective, speed2):
        """task="recover8": pay for standing PROPERLY, not for staying up by any means (TRAINING_LOG §5.41).

        recover7 paid ~+5 per step just for being up (flat alive bonus) and gave its step bonus whenever the
        pelvis moved, so a wobbling robot earned reward for stepping. Here:
          * being up (upright, at height) earns only a little (0.3);
          * the big reward (2.5) is QUIET standing: both feet down, pelvis still, feet in their proper place
            (no one-foot-forward stagger), near the stand pose. Gated by time since the last real push (off for 1 s, ramps in over 1 s), so
            the policy can't fake it by moving;
          * for 2 s after a REAL push (not after its own wobble): 0.5 for being up + the step bonus;
          * corrective steps (recover7) still pay when they move the feet back to their place;
          * every per-step term while up is >= ~0, and a fall costs fall_pen (set_fall_penalty; 200 for
            recover8 runs) so falling on purpose never pays.
        """
        # recover9 (§5.44): recovery pays more and for longer: free for 1.5 s after a push, quiet standing ramps in
        # over the next 1.5 s, and being up while recovering pays 1.5 (recover8: 1 s + 1 s, 0.5)
        g0, g1, w_rec = (75, 75, 1.5) if self.task == "recover9" else (50, 50, 0.5)
        if getattr(self, "step_rec", None):            # §5.75: longer free recovery window after a shove
            g0, g1 = self.step_rec["free"], self.step_rec["ramp"]
        settled = np.clip((self.steps - self.last_push_step - g0) / g1, 0.0, 1.0)
        up = np.exp(-tilt2 / 0.02) * np.exp(-dz ** 2 / 0.002)
        both = float(contact.all())
        still = np.exp(-speed2 / 0.01)                               # ~1 below 0.05 m/s, 0.37 at 0.1 m/s
        stance = np.exp(-self._stance_err() / 0.10)                  # feet in place: 1 at 0, 0.37 at 10 cm, 0.14 at 20 cm
        pose = np.exp(-np.sum(pose_err ** 2) / 1.0)                  # wide: today's standers sit at 0.5-1.0 rad^2
        quiet = both * still * stance * (0.5 + 0.5 * pose)
        flat = 0.0
        if self.flat_sigma:   # §5.57: bonus up to 0.5/step for quiet standing on FLAT soles (a bonus, not a cut: a cut
            tilt2 = sum(np.arccos(np.clip((self.data.xmat[b].reshape(3, 3) @ n)[2], -1.0, 1.0)) ** 2   # made Apollo's
                        for b, n in zip(self.foot_bodies, self._sole_n))                           # standing pay < 0)
            flat = self.flat_w * up * settled * both * still * np.exp(-tilt2 / (2 * self.flat_sigma ** 2))
        even = 0.0
        if getattr(self, "even_w", 0.0):   # §5.70: bonus for quiet standing with the weight split evenly on both feet
            even = self.even_w * up * settled * both * still * self._evenness()
        knee = 0.0
        if self.knee_w:   # §5.54: bonus up to knee_w per step for quiet standing with knees bent >= knee_min (a bonus,
            bend = self._knee_dir * self.data.qpos[self._knee_adr]       # not a cut: standing must always pay > 0)
            knee = self.knee_w * up * settled * both * float(np.mean(np.clip(bend / self.knee_min, 0.0, 1.0)))
        self.last_quiet = float(quiet)
        # --spread-pen (§5.51): once settled, feet out of place (one foot forward, too wide/narrow) cost per m beyond 3 cm,
        # capped at 0.3 per step so being up always pays more than it costs (uncapped x5 taught Apollo to fall at 3 s)
        stagger = min(0.3, self.w_spread * settled * max(0.0, self._stance_err() - 0.03))
        rec = 0.0
        if getattr(self, "step_rec", None):
            rec = self._recovery_terms(contact, settled, up)
        return (self.w_up * up - stagger + knee + flat + even + rec
                + self.w_quiet * up * settled * quiet
                + (1.0 - settled) * (w_rec * up + 3.0 * step_rew)
                + corrective
                - 0.5 * np.sum(contact * foot_speed2)                 # no sliding feet
                - 0.05 * np.sum((action - self.last_action) ** 2)
                - 1e-4 * np.sum(jvel ** 2)
                - 1e-5 * np.sum(torque ** 2))

    def set_reality(self, level):
        """Imperfect data (TRAINING_LOG §5.44), level 0..1 (a dict per robot or one number). Each episode draws its
        own amount up to the level: sensor noise, a biased/noisy body-velocity and height estimate, 0-40 ms
        command delay, per-motor stiffness / torque / joint friction, payload with a CoM shift, slippery or soft
        ground, and sometimes another MuJoCo solver or integrator. Same flaws as realgap.py."""
        self.reality = level if isinstance(level, dict) else {"*": float(level)}

    def set_ladder(self, ease):
        """Apollo ladder: per robot 0..1, scales pushes, bad starts, body randomization and imperfect data
        (0 = exact body, no pushes, normal start). Robots not listed: 1."""
        self.ladder = dict(ease)

    def _apply_reality(self, rng, base):
        """Draw this episode's imperfect data (amounts up to the level), then apply the body/world part."""
        lv = getattr(self, "reality", {})
        lvl = float(lv.get(base, lv.get("*", 0.0))) * self._ease
        self._delay, self._dq, self._rl, self._rp = 0, [], None, None
        if lvl > 0:
            a = lambda: rng.uniform(0, lvl)
            vel, mo, pl = a(), a(), a()
            self._rl = dict(noise=a(), vel=vel, v_bias=rng.uniform(-0.1, 0.1, 3) * vel,
                            h_bias=rng.uniform(-0.02, 0.02) * vel)
            self._delay = int(rng.integers(0, 3)) if rng.random() < lvl else 0
            nu = self.model.nu
            r = rng.random()
            self._rp = dict(kp=rng.uniform(1 - 0.2 * mo, 1 + 0.2 * mo, nu), tq=1 - 0.2 * mo * rng.random(nu),
                            fl=0.02 * mo, pl=0.1 * pl, shift=rng.uniform(-0.03, 0.03, 2) * pl,
                            slip=1 - 0.5 * a() * (rng.random() < 0.5), soft=0.02 + 0.03 * a() * (rng.random() < 0.5),
                            phys="pgs" if r < 0.3 * lvl else None)   # no Euler: it blows up (§5.45)
        self._reality_model()

    def _reality_model(self):
        """Body/world part of the imperfect data, on top of the (randomized) body. Re-applied after a
        mid-episode body change, so the flaws last the whole episode."""
        m, nom = self.model, self._nominal
        rp = self._rp
        if not rp and not getattr(self, "_rdirty", False):
            return                                   # nothing of ours to undo: leave outside edits (realgap.py) alone
        self._rdirty = bool(rp)
        if not self.randomize:                       # nothing else resets these each episode
            m.body_mass[:], m.body_inertia[:] = nom["mass"], nom["inertia"]
            m.geom_friction[:] = nom["friction"]
            m.actuator_gainprm[:], m.actuator_biasprm[:] = nom["gain"], nom["bias"]
            m.actuator_forcerange[:] = nom["force"]
        m.dof_frictionloss[:] = nom["frictionloss"]
        m.body_ipos[:] = nom["ipos"]
        m.geom_solref[:] = nom["solref"]
        m.opt.solver, m.opt.cone, m.opt.integrator = nom["opt"]
        if not rp:
            return
        for act in self.pol_act[self.valid > 0]:
            m.actuator_gainprm[act, 0] *= rp["kp"][act]
            m.actuator_biasprm[act, 1] *= rp["kp"][act]
            m.actuator_forcerange[act] *= rp["tq"][act]
            m.dof_frictionloss[m.jnt_dofadr[m.actuator_trnid[act, 0]]] = rp["fl"] * m.actuator_forcerange[act, 1]
        M = float(nom["mass"].sum())
        m0 = m.body_mass[1]
        m.body_mass[1] += rp["pl"] * M
        m.body_inertia[1] *= m.body_mass[1] / m0
        m.body_ipos[1, :2] += rp["shift"] * M / m.body_mass[1]
        m.geom_friction[:, 0] *= rp["slip"]
        m.geom_solref[self.floor_id, 0] = rp["soft"]
        if rp["phys"] == "pgs":
            m.opt.solver, m.opt.cone = mujoco.mjtSolver.mjSOL_PGS, mujoco.mjtCone.mjCONE_PYRAMIDAL

    def set_stance(self, offsets):
        """Per-robot stand pose change (§5.50), e.g. {"apollo": {"hip_roll": 0.05, "ankle_roll": -0.05}}: radians
        added to both legs in the canonical (Asimov) convention, left as given and right mirrored. Any other key is
        a raw joint name of that robot set to an absolute angle (§5.51 arms, e.g. {"l_elbow_fe": -1.57}).
        "_motors": "playground" swaps in Google's Playground PD gains and no joint damping (§5.53, Apollo only).
        The base height is shifted so the lowest foot stays where it was.
        Moves the start pose, the action centre and the pose reference together. Robots not listed: unchanged."""
        self.stance = {b: dict(v) for b, v in offsets.items()}

    def _roll_in(self, q0):
        """Hip roll (rad, both legs inward) that brings the feet to MAX_WIDTH x pelvis height apart; 0 if they already are."""
        m, k = self.model, (self.body_name, self.model.nq, self.model.nu)
        c = self.__dict__.setdefault("_rolls", {})
        if k not in c:
            d = mujoco.MjData(m)
            i = [scene.POLICY_JOINTS.index(f"{s}_hip_roll_joint") for s in ("left", "right")]

            def width(r):
                d.qpos[:] = q0
                d.qpos[self.pol_qadr[i]] += self.sign[i] * np.array([-r, r])
                mujoco.mj_kinematics(m, d)
                return abs((d.xmat[1].reshape(3, 3).T @ (d.xpos[self.foot_bodies[0]] - d.xpos[self.foot_bodies[1]]))[1])
            want, lo, hi = self.MAX_WIDTH * q0[2], 0.0, np.radians(20.0)
            if width(0.0) <= want or not self.valid[i].all():
                hi = 0.0
            for _ in range(20 if hi else 0):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if width(mid) > want else (lo, mid)
            c[k] = float(hi)
        return c[k]

    def _apply_stance(self, base):
        """Rebuild this body's 'stand' keyframe from its original one plus the stance offsets of its robot."""
        m = self.model
        if not hasattr(self, "_key_orig"):
            self._key_orig, self._gain_orig = {}, {}
        # keyed by body name, not id(m): the pool cache frees models and Python reuses their ids for other bodies
        ko = self._key_orig.setdefault((self.body_name, m.nq, m.nu),
                                       (m.key_qpos[self.key.id].copy(), m.key_ctrl[self.key.id].copy()))
        q, c = ko[0].copy(), ko[1].copy()
        st = getattr(self, "stance", {}).get(base, {})
        if getattr(self, "body_setup", False):                       # §5.101 rule 2
            r = self._roll_in(ko[0])
            if r:
                st = {**st, "hip_roll": st.get("hip_roll", 0.0) - r, "ankle_roll": st.get("ankle_roll", 0.0) + r}
        if st.get("_motors") == "playground":                        # Google's Apollo motor setup (§5.53)
            from robots import apply_playground_motors
            go = self._gain_orig.setdefault((self.body_name, m.nq, m.nu),
                                            (m.actuator_gainprm.copy(), m.actuator_biasprm.copy()))
            apply_playground_motors(m, base, go)
        for j, dv in st.items():
            if j.startswith("_"):
                continue
            if f"left_{j}_joint" not in scene.POLICY_JOINTS:          # a non-leg joint of this robot (e.g. arms):
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)   # absolute angle, held by its own motor
                if jid >= 0:
                    q[m.jnt_qposadr[jid]] = dv
                    c[[a for a in range(m.nu) if m.actuator_trnid[a, 0] == jid]] = dv
                continue
            for side, mirror in (("left", 1.0), ("right", -1.0)):    # right axes are mirrored (scene.STAND_POSE)
                i = scene.POLICY_JOINTS.index(f"{side}_{j}_joint")
                if self.valid[i]:
                    q[self.pol_qadr[i]] += self.sign[i] * mirror * dv
                    c[self.pol_act[i]] += self.sign[i] * mirror * dv
        if st:   # keep the lowest foot where it was (bent knees lower the pelvis), so the soles start on the floor
            d = mujoco.MjData(m)
            d.qpos[:] = ko[0]
            mujoco.mj_kinematics(m, d)
            z0 = min(d.xpos[b][2] for b in self.foot_bodies)
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            q[2] -= min(d.xpos[b][2] for b in self.foot_bodies) - z0
        m.key_qpos[self.key.id], m.key_ctrl[self.key.id] = q, c
        self.q_default, self.ctrl_default = q.copy(), c.copy()
        d0 = mujoco.MjData(m)              # §5.57: each sole's normal in its foot frame, at the stand pose (soles flat)
        d0.qpos[:] = q
        mujoco.mj_kinematics(m, d0)
        self._sole_n = [d0.xmat[b].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0]) for b in self.foot_bodies]
        ki = [scene.POLICY_JOINTS.index(f"{s}_knee_joint") for s in ("left", "right")]
        self._knee_adr = self.pol_qadr[ki]
        self._knee_dir = np.sign(q[self._knee_adr])          # stand poses have bent knees: this sign = bending
        self.pelvis_z0 = float(q[2])

    def set_fall_penalty(self, p):
        self.fall_pen = float(p)

    def set_variants(self, n, seed=0, per_joint=False):
        """Train on n procedurally varied copies of this robot (size, mass, upper-body weight, motor stiffness
        and strength; robots.VARIANT_RANGES) plus the robot itself; a new one is picked every episode."""
        from robots import sample_variants
        if not n:
            self._pool = None
            return
        base = dict(model=self.model, data=self.data, jmap=self._jmap, feet=self._feet, nominal=self._nominal,
                    var=dict(kp=1.0, torque=1.0))
        self._pool = [base]
        for r in sample_variants(self.robot, int(n), seed=seed, per_joint=per_joint):
            self._bind(r.model, joint_map=r.joint_map, foot_bodies=r.foot_bodies)
            self._pool.append(dict(model=self.model, data=self.data, jmap=r.joint_map, feet=r.foot_bodies,
                                   nominal=self._nominal, var=r.variant))
        self._use_body(self._pool[0])

    def _use_body(self, b):
        self._bind(b["model"], data=b["data"], joint_map=b["jmap"], foot_bodies=b["feet"])
        self._nominal = b["nominal"]
        self.var_kp, self.var_tq = b["var"]["kp"], b["var"]["torque"]

    # ---- behaviour observation (what the robot does, for logs only) -------------------------------
    def _yaw(self):
        R = self.data.xmat[1].reshape(3, 3)
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def _track_behaviour(self, g):
        d, bh = self.data, self._bh
        fp = np.array([d.xpos[b][:2] for b in self.foot_bodies])
        contact = self._foot_contacts()
        bh["slide"] += float(np.sum(contact * np.linalg.norm(fp - bh["fp"], axis=1)))   # feet moving while on the floor
        bh["fp"] = fp
        bh["max_tilt"] = max(bh["max_tilt"], float(np.degrees(np.arccos(np.clip(-g[2], -1, 1)))))
        bh["one_foot"] += int(contact.sum() < 2)                    # time spent on one foot (or none)
        bh["lifts"] += int(np.sum(contact & ~bh["c"]))              # foot touch-downs = steps / hops
        if bh["first_lift"] is None and bh["c"].all() and not contact.all():
            bh["first_lift"] = "left" if not contact[0] else "right"
        bh["c"] = contact
        a = np.asarray(self.last_action[:12], float)
        if bh["prev_a"] is not None:
            bh["jit"] += float(np.mean(np.abs(a - bh["prev_a"])))   # action jitter
        bh["prev_a"] = a.copy()

    def _behaviour_summary(self, fell):
        """How the episode went: seconds, how it fell (forward/back/left/right/sink), stance width change,
        feet sliding, turning, largest tilt."""
        d, bh = self.data, self._bh
        R = d.xmat[1].reshape(3, 3)
        up, fwd = R[:, 2], R[:, 0].copy()
        fwd[2] = 0
        fwd /= np.linalg.norm(fwd) + 1e-9
        left = np.array([-fwd[1], fwd[0], 0.0])
        lean_f, lean_l = float(up @ fwd), float(up @ left)
        how = None
        if fell:
            tilt = np.degrees(np.arccos(np.clip(up[2], -1, 1)))
            if tilt < 30:
                how = "sink"
            elif abs(lean_f) >= abs(lean_l):
                how = "forward" if lean_f > 0 else "back"
            else:
                how = "left" if lean_l > 0 else "right"
        st = self._stance()
        turn = np.degrees(np.angle(np.exp(1j * (self._yaw() - bh["yaw0"]))))
        secs = self.steps * self.model.opt.timestep * FRAME_SKIP
        return dict(secs=secs, fell=how, d=float(self.body_d), bad_start=bool(self.started_bad), quiet=bool(self.quiet),
                    one_foot=bh["one_foot"] / max(self.steps, 1), steps_10s=bh["lifts"] / max(secs, 0.02) * 10,
                    jitter=bh["jit"] / max(self.steps - 1, 1), first_lift=bh["first_lift"],
                    after_push=bool(fell) and (self.steps - self.last_push_step) * 0.02 <= 1.5,
                    width_cm=float((st[0] - self._stance0[0]) * 100), slide_cm=float(bh["slide"] * 100),
                    turn_deg=float(abs(turn)), max_tilt=bh["max_tilt"],
                    drift_cm=float(np.linalg.norm(d.qpos[0:2] - self.home_xy) * 100))

    # ---- round 3: body pool + curriculum (build_pool.py, ppo_direct.py) ----------------------------
    def set_body_pool(self, pool_dir, bases, cache=8):
        """Train on pre-built bodies (bodies/<pool>/*.mjb); a new body each episode. Hold-out robots are never in a pool."""
        import json
        from pathlib import Path
        from robots import UNSEEN
        assert not set(bases) & set(UNSEEN), "unseen test robots must never be used in training"
        self.body_pool = {}
        shared = {}                    # identical joint maps / signs / feet stored once (big pools, 8 processes)
        for f in sorted(Path(pool_dir).glob("*.json")):
            meta = json.loads(f.read_text())
            if meta["base"] in bases and meta["base"] not in UNSEEN:
                meta["file"] = str(f.with_suffix(".mjb"))
                for k in ("joint_map", "sign", "foot_bodies"):
                    meta[k] = shared.setdefault((k, tuple(meta[k])), meta[k])
                self.body_pool[f.stem] = meta
        self.pool_bases = sorted({m["base"] for m in self.body_pool.values()})
        self._pool_sorted = {}         # base -> (difficulties ascending, names): pick by difficulty without a scan
        for b in self.pool_bases:
            items = sorted((m["variant"]["d"], n) for n, m in self.body_pool.items() if m["base"] == b)
            self._pool_sorted[b] = (np.array([d for d, _ in items]), [n for _, n in items])
        self._cache, self._cache_max = {}, int(cache)
        self.beta = {b: self.beta.get(b, 0.2) for b in self.pool_bases}

    def set_exact_share(self, p):
        """§5.73: chance that a real robot's episode uses its exact real model instead of a variant."""
        self.exact_share = float(p)

    def set_base_weights(self, w):
        """Chance of each training robot being picked at reset (need-based sampling, ppo_direct.py)."""
        self.base_weights = dict(w)

    def set_beta(self, beta):
        self.beta.update(beta)

    def set_episode_seconds(self, s):
        self.ep_seconds = float(s)
        self.max_steps = int(self.ep_seconds / (self.model.opt.timestep * FRAME_SKIP))

    def set_mid_change(self, p):
        self.mid_change_p = float(p)

    def set_push_by_height(self, on=True):
        self.push_by_height = bool(on)

    def _pick_pool_body(self, rng):
        w = getattr(self, "base_weights", None)
        if w:
            p = np.array([w.get(b, 0.0) for b in self.pool_bases], float)
            base = self.pool_bases[rng.choice(len(p), p=p / p.sum())]
        else:
            base = self.pool_bases[rng.integers(len(self.pool_bases))]
        ds, names = self._pool_sorted[base]
        k = max(int(np.searchsorted(ds, self.beta.get(base, 0.2) + 1e-9, side="right")), 1)
        name = names[rng.integers(k)]
        if base != "proc" and ds[0] == 0.0 and rng.random() < getattr(self, "exact_share", 0.0):
            name = names[0]                          # §5.73: the robot's EXACT real model (difficulty 0), not a variant
        if getattr(self, "force_body", None):        # tests: a chosen body instead of a random one
            name = self.force_body
        if name not in self._cache:
            if len(self._cache) >= self._cache_max:
                self._cache.pop(list(self._cache)[rng.integers(len(self._cache))])
            meta = self.body_pool[name]
            model = mujoco.MjModel.from_binary_path(meta["file"])
            fix_joint_limits(model)
            self._bind(model, joint_map=meta["joint_map"], foot_bodies=tuple(meta["foot_bodies"]))
            self._cache[name] = dict(model=model, data=self.data, jmap=meta["joint_map"],
                                     feet=tuple(meta["foot_bodies"]), nominal=self._nominal,
                                     var=dict(kp=1.0, torque=1.0), sign=np.array(meta["sign"], float))
        b = self._cache[name]
        self._use_body(b)
        self.sign = b["sign"]
        meta = self.body_pool[name]
        self.body_name, self.body_d, self.body_var = name, meta["variant"]["d"], meta["variant"]

    BODY_PROPS = ("mass", "height", "hip_kp", "knee_kp", "ankle_kp", "hip_tau", "knee_tau", "ankle_tau", "ankle_roll_tau")

    def body_props(self):
        """§5.65: what the body IS, as numbers any robot has (used only as a training target, never seen by the policy):
        log of total mass (kg), stand height (m), and hip/knee/ankle motor stiffness and torque limits in body units
        (/ (M g L)), from the CURRENT model (after the hidden per-episode variation). NaN where a joint is missing."""
        m = self.model
        M = float(m.body_mass[1:].sum())
        MgL = M * 9.81 * max(self.pelvis_z0, 0.05)
        idx = {j: scene.POLICY_JOINTS.index(f"left_{j}_joint") for j in ("hip_pitch", "knee", "ankle_pitch", "ankle_roll")}
        kp = lambda j: m.actuator_gainprm[self.pol_act[idx[j]], 0] / MgL if self.valid[idx[j]] else np.nan
        tau = lambda j: m.actuator_forcerange[self.pol_act[idx[j]], 1] / MgL if self.valid[idx[j]] else np.nan
        v = [M, self.pelvis_z0, kp("hip_pitch"), kp("knee"), kp("ankle_pitch"), tau("hip_pitch"), tau("knee"),
             tau("ankle_pitch"), tau("ankle_roll")]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.log(np.array(v, dtype=np.float64)).astype(np.float32)

    def _critic_priv(self):
        """Privileged facts for the CRITIC only (never the policy): body facts + this body's variant numbers."""
        v = self.body_var
        return np.concatenate([self._priv, np.array([
            self.body_d, v.get("scale", 1.0) - 1.0, v.get("mass", 1.0) - 1.0, v.get("upper", 1.0) - 1.0,
            v.get("kp", 1.0) - 1.0, v.get("torque", 1.0) - 1.0, v.get("foot", 1.0) - 1.0,
            self.pelvis_z0 - 0.7], dtype=np.float32)]).astype(np.float32)

    def set_bad_start(self, p, wide_max=None, flat=None):
        self.bad_start = float(p)
        if wide_max is not None:
            self.bad_wide_max = float(wide_max)
        if flat is not None:
            self.bad_flat = bool(flat)

    def set_harness(self, strengths):
        """Support harness (training aid, like a gantry): a spring-damper force on the pelvis that holds its stand
        height, keeps it over its feet (§5.82) and an upright torque, scaled by `strength` (1 = carries the full body weight / beats toppling).
        Faded out by the trainer as the robot learns. Not seen by the policy."""
        self.harness = {k: float(v) for k, v in strengths.items()}

    def _harness_wanted(self):
        """§5.82 in walking mode the harness holds only while a step / walk command is on, so "stand still" is always
        balanced by the robot alone; without walking mode it holds all the time, as before."""
        return self.h_s if (getattr(self, "walk", None) is None or self._moving()) else 0.0

    def _settled(self):
        """§5.82 safe to let go: both feet down, upright (< 3 deg), slow, at stand height, weight over the feet."""
        d, L = self.data, max(self.pelvis_z0, 0.05)
        return bool(self._foot_contacts().all() and d.xmat[1].reshape(3, 3)[2, 2] > np.cos(np.radians(3.0))
                    and np.abs(self._body_velocity()).max() < 0.02 and abs(d.qpos[2] - self.pelvis_z0) < 0.02 * L
                    and np.linalg.norm(self._com_offset() - self._com_ref) < 0.06 * L)

    def _apply_harness(self):
        m, d, s = self.model, self.data, self.h_now
        M, h, g = float(m.body_subtreemass[1]), float(self.pelvis_z0), 9.81
        k = M * g / 0.10                               # full body weight at 10 cm below stand height
        c = 2.0 * np.sqrt(k * M)                       # critically damped
        fz = np.clip(k * (h - d.qpos[2]) - c * d.qvel[2], 0.0, 1.5 * M * g)   # pushes up only
        up = d.xmat[1].reshape(3, 3)[:, 2]             # pelvis up-axis in world
        err = np.cross(up, [0.0, 0.0, 1.0])            # rotation axis * sin(tilt) that brings it upright
        kr = 2.0 * M * g * h                           # twice the toppling stiffness M g h
        cr = 2.0 * np.sqrt(kr * M * h * h)
        w = d.cvel[1][:3]                              # pelvis angular velocity (world)
        tau = kr * err - cr * np.array([w[0], w[1], 0.0])
        # §5.81 semi-implicit damping: a light pelvis (g1, h2, adam_lite) made the explicit damping overshoot every
        # substep and the harness itself threw the robot over. A = pelvis angular response to a torque (world frame).
        R = d.xmat[1].reshape(3, 3)
        A = R @ self._h_inv_inertia @ R.T
        tau = np.linalg.solve(np.eye(3) + s * m.opt.timestep * cr * A, tau)
        # §5.82 keep the body over its feet: without this it swung 20-47 cm away and dropped as soon as support ended.
        # Spring on the CoM's distance from its stand place between the feet (4x the toppling stiffness M g / h).
        o = self._com_offset() - self._com_ref
        fx, fy = R[:2, 0] / (np.hypot(R[0, 0], R[1, 0]) + 1e-9)
        kh = 4.0 * M * g / h
        away = np.array([fx * o[0] - fy * o[1], fy * o[0] + fx * o[1]])
        if getattr(self, "walk", None) and self._moving():
            # §5.84 the place to hold sways with the rhythm; following its speed too keeps it on time (was 1/4 stride late)
            y, vy = self.sway()
            away = away - y * np.array([-fy, fx])
            v_go = self._amp * np.sqrt(g * h) if self.walk_table else 0.0     # §5.97 it walks along at the asked speed
            fh = -kh * away - 2.0 * np.sqrt(kh * M) * (d.qvel[:2] - vy * np.array([-fy, fx]) - v_go * np.array([fx, fy]))
        else:
            fh = -kh * away - 2.0 * np.sqrt(kh * M) * d.qvel[:2]
        if self.own_shift and self.weight_first and self._hold is not None:
            side = np.array([-fy, fx])             # §5.91 waiting for the weight shift: no sideways push, the policy does it
            fh = fh - (fh @ side) * side
        fh *= min(1.0, 0.5 * M * g / (np.linalg.norm(fh) + 1e-9))        # at most half the body weight
        d.xfrc_applied[1, :] = 0.0
        d.xfrc_applied[1, :2] = s * fh
        d.xfrc_applied[1, 2] = s * fz
        d.xfrc_applied[1, 3:6] = s * tau

    def _measure_harness_inertia(self):
        """§5.81 inverse inertia the harness torque feels at the pelvis (free-joint rotation, body frame)."""
        m, d = self.model, self.data
        rhs = np.zeros((3, m.nv)); rhs[np.arange(3), np.arange(3, 6)] = 1.0
        out = np.zeros_like(rhs)
        mujoco.mj_solveM(m, d, out, rhs)
        self._h_inv_inertia = out[:, 3:6]

    def set_com_weight(self, w=0.0, sigma2=0.003):
        self.w_com, self.com_sigma2 = float(w), float(sigma2)

    def _com_offset(self):
        """Whole-body CoM minus the middle of the feet, in the pelvis heading frame (forward, left), metres."""
        d = self.data
        fx, fy = d.xmat[1].reshape(3, 3)[:2, 0]
        n = np.hypot(fx, fy) + 1e-9
        fwd, left = np.array([fx, fy]) / n, np.array([-fy, fx]) / n
        rel = d.subtree_com[1][:2] - np.mean([d.xpos[b][:2] for b in self.foot_bodies], axis=0)
        return np.array([rel @ fwd, rel @ left])

    def _capture_reward(self):
        """exp(-|xi|^2/sigma2): xi = CoM offset over the feet (vs the stand pose) + v/omega (capture point),
        in pelvis heights, omega = sqrt(g / CoM height). Rewards keeping the 'where I'd stop' point over the feet."""
        d = self.data
        fx, fy = d.xmat[1].reshape(3, 3)[:2, 0]
        n = np.hypot(fx, fy) + 1e-9
        v = d.qvel[0:2]
        v_hf = np.array([v[0] * fx + v[1] * fy, -v[0] * fy + v[1] * fx]) / n
        omega = np.sqrt(9.81 / max(d.subtree_com[1][2], 0.1))
        xi = (self._com_offset() - self._com_ref + v_hf / omega) / self.pelvis_z0
        return float(np.exp(-np.sum(xi ** 2) / self.com_sigma2))

    def ideal_stance(self, knee_deg=17.2):
        """§5.60: this robot's ideal stand pose as set_stance offsets: knee bent knee_deg, pelvis level and soles flat
        (hip + knee + ankle = 0), ankle pitch chosen so the CoM is over the middle of the soles. Computed from the
        model only (works for robots never trained on)."""
        m = self.model
        J = {j: [scene.POLICY_JOINTS.index(f"{s}_{j}_joint") for s in ("left", "right")] for j in ("hip_pitch", "knee", "ankle_pitch")}
        key = m.key_qpos[self.key.id].copy()
        kc = {j: self.sign[J[j][0]] * key[self.pol_qadr[J[j][0]]] for j in J}
        knee = np.radians(knee_deg)
        base = self._base_now
        old = getattr(self, "stance", {}).get(base)

        def com_ahead(ank):
            self.set_stance({**getattr(self, "stance", {}), base: {"hip_pitch": -(knee + ank) - kc["hip_pitch"],
                                                                     "knee": knee - kc["knee"], "ankle_pitch": ank - kc["ankle_pitch"]}})
            self._apply_stance(base)
            d = mujoco.MjData(m)
            d.qpos[:] = m.key_qpos[self.key.id]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            soles = [g for g in range(m.ngeom) if "_foot" in (m.geom(g).name or "") and "collision" in m.geom(g).name]
            return d.subtree_com[1][0] - np.mean([d.geom_xpos[g][0] for g in soles])
        lo, hi = -0.6, 0.4
        s_hi = com_ahead(hi) > 0
        for _ in range(25):
            mid = (lo + hi) / 2
            if (com_ahead(mid) > 0) == s_hi:
                hi = mid
            else:
                lo = mid
        ank = (lo + hi) / 2
        out = {"hip_pitch": -(knee + ank) - kc["hip_pitch"], "knee": knee - kc["knee"], "ankle_pitch": ank - kc["ankle_pitch"]}
        st = dict(getattr(self, "stance", {}))
        if old is None:
            st.pop(base, None)
        else:
            st[base] = old
        self.set_stance(st)
        self._apply_stance(base)
        return out

    # §5.64 reference stiffness per joint group, kp / (M g L) per radian, L = stand pelvis height: the median of the
    # 11 measured robots. A joint softer than this gets a wider command range (ref / kp, at most x4), so the same
    # action asks for about the same torque in body units on every robot; stiffer joints keep x1.
    CMD_REF = {"hip": 0.38, "knee": 0.57, "ankle": 0.15, "waist": 0.38}

    def set_cmd_scale(self, on=True):
        """§5.64: one rule for every robot - each joint's command range x clip(reference stiffness / its stiffness, 1, 4),
        stiffness in body units (kp / (M g L)). Soft motors (H2, H1-2 ankles) can then reach their full torque."""
        self.cmd_scale_on = bool(on)

    def _cmd_scale(self):
        m = self.model
        MgL = m.body_subtreemass[1] * 9.81 * max(self.pelvis_z0, 0.05)
        kp = m.actuator_gainprm[self.pol_act, 0] / MgL
        ref = np.array([self.CMD_REF["knee" if "knee" in j else "ankle" if "ankle" in j else "waist" if "waist" in j
                                     else "hip"] for j in scene.POLICY_JOINTS])
        return np.clip(ref / np.maximum(kp, 1e-6), 1.0, 4.0) * (self.valid > 0) + (self.valid == 0)

    def set_walk(self, on=True, stand_p=0.3, resample_s=5.0, clock=False, step_only=False):
        """§5.77 WALKING: the policy also senses a command (forward speed, sideways speed, turn rate), in body units
        (speed / sqrt(g L), turn rate x sqrt(L / g); L = stand pelvis height), the same scale for every robot. Each
        episode (and every resample_s) a new command is drawn: with stand_p "stand still" (0), otherwise up to the
        current range (set_walk_range, grown during training). Zero command -> the standing reward exactly as before."""
        self.walk = dict(stand_p=float(stand_p), resample=int(resample_s / DT_CTRL), scale=0.0, clock=bool(clock),
                         step_only=bool(step_only))
        self.cmd, self.phase, self.stepping = np.zeros(3), 0.0, False
        if not getattr(self, "_cmd_dims", False):
            self.frame_dim += 3 + (2 if clock else 0)
        self._cmd_dims = True
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.frame_dim * self.history,), np.float32)

    STRIDE_T = 3.0      # §5.78 one full stride (left + right step) = 3 body time units, sqrt(L / g) (~1 s at L = 1 m)
    SWING = 0.4         # each foot is in the air for 40 % of the stride: left 0.0-0.4, right 0.5-0.9

    def _moving(self):
        """Walking (a non-zero command) or stepping in place (§5.79) - the rhythm runs."""
        return getattr(self, "walk", None) is not None and (bool(np.any(np.abs(self.cmd) > 1e-6)) or self.stepping)

    def _clock(self):
        """§5.78 the stepping rhythm the policy senses: (sin, cos) of the stride phase while walking, (0, 0) standing."""
        if not self._moving():
            return np.zeros(2)
        return np.array([np.sin(2 * np.pi * self.phase), np.cos(2 * np.pi * self.phase)])

    def _swing(self):
        """Which feet the rhythm says should be in the air now (left, right)."""
        return np.array([self.phase < self.SWING, 0.5 <= self.phase < 0.5 + self.SWING])

    DIR_MAX = (0.10, 0.05, 0.04, 0.15)   # §5.115 body units: forward, back, sideways, turn (0.15 = ~28 deg/s at L = 0.8 m)
    WALK_MAX = (0.20, 0.08, 0.40)   # body units at full range: forward (backward = half), sideways, turn

    def set_walk_range(self, scale):
        """Fraction (0..1) of WALK_MAX that commands are drawn from - the walking curriculum."""
        self.walk["scale"] = float(scale)

    def set_command(self, cmd, stepping=False):
        """Fixed command in body units (tests, the viewer); stepping=True with a zero command = step in place."""
        self.cmd, self.stepping = np.asarray(cmd, float), bool(stepping)
        self.walk["fixed"] = True

    def _sample_command(self, go=False):
        w, r = self.walk, self.np_random
        if w.get("fixed"):
            return
        if self.walk_table:                          # §5.97 stand, step in place (20 % of the rest), or walk forward
            self.cmd, self.stepping = np.zeros(3), bool(go or r.random() >= w["stand_p"])
            self._sw_prev = np.zeros(2, bool)
            if self.walk_dirs:                       # §5.115 shares: dir_mix (forward 35 %, back 20, sideways 20, turn 15, forward + turn 10; of the 80 % that walk)
                if self.stepping and r.random() >= 0.2:
                    k, u, s = r.random(), r.uniform(0.3, 1.0, 2), r.choice([-1.0, 1.0])
                    fwd, back, side, turn = self.DIR_MAX
                    m = self.dir_mix
                    self.cmd[:] = ([fwd * u[0], 0, 0] if k < m[0] else [-back * u[0], 0, 0] if k < m[1] else [0, s * side * u[0], 0] if k < m[2]
                                   else [0, 0, s * turn * u[0]] if k < m[3] else [fwd * u[0], 0, s * turn * u[1]])
                return
            if self.stepping and r.random() >= 0.2:
                self.cmd[0] = r.uniform(0.2, 1.0) * w["scale"] * self.WALK_MAX[0]
                if self.walk_back and r.random() < self.walk_back:
                    self.cmd[0] *= -0.5
            return
        if w.get("step_only"):                       # §5.79 stage 1: stand still, or step in place to the rhythm
            self.cmd, self.stepping = np.zeros(3), bool(r.random() >= w["stand_p"])
            self._sw_prev = np.zeros(2, bool)
            return
        if r.random() < w["stand_p"] or w["scale"] <= 0:
            self.cmd = np.zeros(3)
            return
        f, (vx, vy, wz) = w["scale"], self.WALK_MAX
        self.cmd = np.array([r.uniform(-0.5, 1.0) * vx * f, r.uniform(-1, 1) * vy * f, r.uniform(-1, 1) * wz * f])

    def _body_velocity(self):
        """Pelvis velocity in the heading frame, body units: (forward, left) / sqrt(g L), turn rate x sqrt(L / g)."""
        d = self.data
        q = d.qpos[3:7]
        yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
        c, s = np.cos(yaw), np.sin(yaw)
        v = d.qvel[0:2]
        L = max(self.pelvis_z0, 0.05)
        R = d.xmat[1].reshape(3, 3)
        wz = (R @ d.qvel[3:6])[2]                     # free-joint angular velocity is in the body frame
        return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], 0.0]) / np.sqrt(9.81 * L) + np.array([0, 0, wz * np.sqrt(L / 9.81)])

    # §5.83 THE STEP TABLE, the same for every robot: change of the lifting leg's pitch angles from the robot's own stand
    # pose at the top of the lift, degrees in the angle language (180 = straight). Sums to 0, so the sole stays flat.
    #   stand 171 / 163 / 81 (hip / knee / ankle)  ->  top of the lift 154.5 / 130 / 64.5   (standing leg: no change)
    # Pitch only: roll and yaw are never moved by the table, they belong to the policy (balance, turning).
    STEP_BEND = np.radians(33.0)     # knee, 163 -> 130
    STEP_TABLE = dict(hip_pitch=-0.5, knee=1.0, ankle_pitch=-0.5)      # share of the knee's bend per joint

    def set_step_motion(self, on=True, weight_first=False, own_shift=False, shift_roll=False, land_wide=0.0):
        self.land_wide = float(land_wide) if on else 0.0
        self.shift_roll = bool(on and weight_first and shift_roll)
        self.WEIGHT_FIRST = 0.9 if self.shift_roll else 0.7      # §5.93 with the shift in the table: lift at 90 %
        self.step_motion, self.weight_first = bool(on), bool(on and weight_first)
        self.own_shift = bool(on and own_shift)

    # §5.88 WEIGHT FIRST, THEN LIFT, the same for every robot. Robots fell toward the foot they lifted: the rhythm raised
    # it while the weight was still in the middle. Now the rhythm waits just before each lift until the balance point
    # (CoM + speed / w0, sideways, where the body would come to rest) is over toward the other foot: at least 70 % of
    # where a natural sway has it at that moment (a bit over half way to that foot). Balanced sway -> no waiting at all.
    WEIGHT_FIRST = 0.7

    def _balance_side(self):
        """Sideways balance point now (left +, m from the middle of the feet, vs the stand pose)."""
        d = self.data
        mujoco.mj_subtreeVel(self.model, d)
        fx, fy = d.xmat[1].reshape(3, 3)[:2, 0]
        n = np.hypot(fx, fy) + 1e-9
        v = d.subtree_linvel[1]
        return (self._com_offset() - self._com_ref)[1] + (-fy * v[0] + fx * v[1]) / n / np.sqrt(9.81 / max(self.pelvis_z0, 0.05))

    # §5.93 rows t1 / t4 of the step table, "body sideways over the standing foot", the same for every robot: while the
    # rhythm waits, both hips and ankles roll toward the standing foot, a little more every tick, until the balance point is
    # there (so each body gets the few degrees it needs); during the lift the roll goes back to 0.
    SHIFT_MAX = np.radians(12.0)
    SHIFT_RATE = 0.4                 # rad per body time unit sqrt(L / g)  (~80 deg/s at L = 0.75 m); chosen with diag/shift_speed.py

    def set_step_pay(self, wait_free=False, fall_pen_step=None):
        self.wait_free, self.fall_pen_step = bool(wait_free), fall_pen_step

    # §5.95 LAND WIDE, the same for every robot: the lifted foot used to land 4-6 cm from the other one (stand: 21-33 cm) and
    # the robot tipped over sideways. The lifting leg's hip rolls outward by land_wide x the missing foot distance / leg
    # length (at most 20 deg), and eases back once the foot is down.
    OUT_MAX, OUT_RATE = np.radians(20.0), 0.8       # rate: rad per body time unit sqrt(L / g)

    def _foot_width(self):
        d = self.data
        fx, fy = d.xmat[1].reshape(3, 3)[:2, 0]
        gap = d.xpos[self.foot_bodies[0]][:2] - d.xpos[self.foot_bodies[1]][:2]
        return float(-fy * gap[0] + fx * gap[1]) / (np.hypot(fx, fy) + 1e-9)

    # §5.107 STEP TOWARD THE FALL, the same for every robot: a body moving at speed v (body units) too fast comes to rest v x L
    # further on, so that is where the lifted foot has to land. Forward / back: that leg's hip pitch by v / 0.9 rad (leg = 0.9 L), the
    # ankle the opposite; the leg eases back once the foot is down. Sideways: the hip roll of land-wide, further out. Below CATCH_FREE
    # (normal swaying) nothing changes. (Stepping faster, or lifting without waiting for the weight shift, did not help: §5.107.)
    CATCH_FREE, CATCH_MAX = 0.06, np.radians(30.0)

    # §5.108 THE FORMULA IS ONLY A HELP: this share of all its joint moves (lift, stride, weight shift, land wide, step toward the fall), the
    # same for every robot. The pay for matching its pose shrinks with it and goes to the asked speed, so RL has to find the rest itself.
    def set_feet_w(self, feet=0.0):
        self.feet_w = float(feet)

    def set_walk_dirs(self, on=False, mix=None):
        self.walk_dirs = bool(on)
        if mix:                                      # shares of the walking commands: forward, back, sideways, turn, forward + turn
            self.dir_mix = np.cumsum(mix) / np.sum(mix)

    def set_step_way(self, pay=0.0):
        self.step_w = float(pay)

    # §5.118 PAY PER STEP, the same for every robot, body units: in one stride (3 time units) each foot has to travel 3 x the asked speed
    # (forward, left) and turn 3 x the asked turn rate; in a turn the outer foot also walks the longer way. A step is worth 0 when the foot
    # comes down where it left, 1 exactly at the asked place, less again beyond it or sideways of it. Paid tick by tick as the foot gets
    # closer, so the pay comes with the move that earned it. A step that catches a shove is not judged.
    def _step_way(self, i, new, up=False):
        d, b = self.data, self.foot_bodies[i]
        if new:
            T, L, vx, vy, wz = self.STRIDE_T, max(self.pelvis_z0, 0.05), self._amp, self._amp2[0], self._amp2[1]
            fx, fy = d.xmat[1].reshape(3, 3)[:2, 0] / (np.hypot(*d.xmat[1].reshape(3, 3)[:2, 0]) + 1e-9)
            side = 0.5 * self._stand_w / L * (1.0 if i == 0 else -1.0)
            want = T * np.array([vx - wz * side, vy, wz]) / (T * np.array(self.DIR_MAX)[[0, 2, 3]])
            self._stp[i] = dict(p=d.xpos[b][:2].copy(), R=d.xmat[b].reshape(3, 3).copy(), f=(fx, fy), want=want, size=max(float(np.linalg.norm(want)), 0.4), ok=True, air=False)
            self._stp[i]["was"] = self._step_worth(i)
            return 0.0
        s = self._stp[i]
        if s is None:
            return 0.0
        s["ok"] = s["ok"] and not np.any(self._ve)
        s["air"] = s["air"] or up                      # counted from the first tick off the floor to the end of the lift, landing included
        if not (s["ok"] and s["air"]):
            return 0.0
        now = self._step_worth(i)
        gain, s["was"] = now - s["was"], now
        return gain

    def _step_worth(self, i):
        d, b, s = self.data, self.foot_bodies[i], self._stp[i]
        g, (fx, fy), T, L = d.xpos[b][:2] - s["p"], s["f"], self.STRIDE_T, max(self.pelvis_z0, 0.05)
        R = d.xmat[b].reshape(3, 3) @ s["R"].T
        way = np.array([(fx * g[0] + fy * g[1]) / L, (-fy * g[0] + fx * g[1]) / L, np.arctan2(R[1, 0], R[0, 0])]) / (T * np.array(self.DIR_MAX)[[0, 2, 3]])
        return float(np.clip(1.0 - np.linalg.norm(way - s["want"]) / s["size"], -0.5, 1.0))

    def set_side_steps(self, gain=0.0):
        self.side_land, self.side_gain = bool(gain), float(gain) or 1.0

    def set_straight(self, pay=0.0):
        self.straight = float(pay)

    def set_hold_speed(self, on=False):
        self.hold_speed = bool(on)

    def set_alone(self, share=0.0):
        self.alone_p = float(share)

    def set_walk_back(self, share=0.0):
        self.walk_back = float(share)

    def set_formula(self, share=1.0):
        self.formula = float(share)

    def set_catch(self, gain=0.0):
        self.catch = float(gain)

    def _update_catch(self):
        L = max(self.pelvis_z0, 0.05)
        e = np.zeros(2)
        if self._moving():
            v = self._com_velocity()
            e = np.array([v[0] - self._amp, v[1] - self._amp2[0] - self.sway()[1] / np.sqrt(9.81 * L)])
            if self.step_w:                            # §5.118 slower than asked is not a fall: only too fast, or moving the other way
                ask = np.array([self._amp, self._amp2[0]])
                w = e + ask
                e = w - np.clip(w, np.minimum(ask, 0.0), np.maximum(ask, 0.0))
        self._ve = np.sign(e) * np.maximum(np.abs(e) - self.CATCH_FREE, 0.0)
        lifting = self._swing() if self._moving() and self._hold is None else np.zeros(2, bool)
        want = np.clip(self.catch * self._ve[0] / 0.9, -self.CATCH_MAX, self.CATCH_MAX)
        w0 = np.sqrt(9.81 / L)
        up, down = 2.0 * w0 * DT_CTRL, 0.4 * w0 * DT_CTRL                          # rad per tick: quick while lifted, slow on the floor
        self._cap = np.where(lifting, self._cap + np.clip(want - self._cap, -up, up), self._cap - np.clip(self._cap, -down, down))

    def _com_velocity(self):
        """Speed of the whole body's CoM in the heading frame, body units (forward, left)."""
        d = self.data
        mujoco.mj_subtreeVel(self.model, d)
        fx, fy = d.xmat[1].reshape(3, 3)[:2, 0]
        n, v = np.hypot(fx, fy) + 1e-9, d.subtree_linvel[1]
        return np.array([fx * v[0] + fy * v[1], -fy * v[0] + fx * v[1]]) / n / np.sqrt(9.81 * max(self.pelvis_z0, 0.05))

    def _update_out(self):
        L = max(self.pelvis_z0, 0.05)
        lifting = self._swing() if self._moving() and self._hold is None else np.zeros(2, bool)
        # §5.117 walking sideways at v the feet land in turn 1.5 v (body units) wider and closer than the stand width: (left, right) foot
        want = self._stand_w + (1.5 * self._amp2[0] * L * np.array([1.0, -1.0]) if self.side_land else 0.0)
        miss = np.clip(self.land_wide * (want - self._foot_width()) / (0.9 * L), 0.0, self.OUT_MAX)
        step = self.OUT_RATE * np.sqrt(9.81 / L) * DT_CTRL
        if self.catch:                               # §5.107 the leg on the side it falls to lands further out
            side = np.clip(self.catch * self._ve[1] * np.array([1.0, -1.0]) / 0.9, 0.0, None)
            miss, step = np.clip(miss + side, 0.0, self.CATCH_MAX), step * (1.0 + 1.5 * (side > 0))
        self._out = self._out + np.clip(np.where(lifting, miss, 0.0) - self._out, -step, step)

    # §5.97 THE TABLE WALKS, the same for every robot: at speed v (body units) each foot, seen from the hip, goes back at speed v
    # while it is on the floor (60 % of the stride) and swings forward again while it is lifted: hip pitch +-v rad (3 stride units
    # x 0.6 / 2 / a leg of 0.9 L), ankle the opposite so the sole stays flat. v = 0 is stepping in place, exactly as before.
    def set_walk_table(self, on=True, speed_line=False):
        self.walk_table, self.speed_line = bool(on), bool(speed_line)

    def _update_walk(self):
        w0 = np.sqrt(9.81 / max(self.pelvis_z0, 0.05))
        want = float(self.cmd[0]) if self._moving() else 0.0
        self._amp = self._amp + float(np.clip(want - self._amp, -0.1 * w0 * DT_CTRL, 0.1 * w0 * DT_CTRL)) if self._moving() else 0.0
        want2 = self.cmd[1:3] if self._moving() else np.zeros(2)
        self._amp2 = self._amp2 + np.clip(want2 - self._amp2, -w0 * DT_CTRL * np.array([0.04, 0.15]), w0 * DT_CTRL * np.array([0.04, 0.15])) if self._moving() else np.zeros(2)
        v = self._body_velocity()
        self._v_slow = self._v_slow + (v - self._v_slow) * min(1.0, DT_CTRL * w0 / (2.0 * self.STRIDE_T))     # §5.113 over ~2 strides: the slow turn, without the sway of each step
        self._v_avg = self._v_avg + (v - self._v_avg) * min(1.0, DT_CTRL * w0 / (0.5 * self.STRIDE_T))     # mean over ~half a stride
        now = tuple(self.cmd) if self._moving() else None
        self._cmd_t = self._cmd_t + 1 if self._moving() and now == getattr(self, "_cmd_was", None) else 0
        self._cmd_was = now
        if self._moving():
            self._mv_t += 1
            if self.walk_dirs:
                on = np.abs(self.cmd) > (0.02, 0.01, 0.03)
                if on.any() and self._cmd_t * DT_CTRL > 1.0:         # the same score for any direction: mean share of the asked speeds
                    self._spd[0] += float(np.mean(v[on] / self.cmd[on]))
                    self._spd[1] += 1.0
            elif abs(want) > 0.02 and self._cmd_t * DT_CTRL > 1.0:     # score: speed reached / asked, after 1 s to get going
                self._spd[0] += v[0] * np.sign(want)
                self._spd[1] += abs(want)

    def stride(self):
        """Hip pitch of each leg now (left, right), rad, + = foot forward: -v -> +v while lifted, +v -> -v on the floor."""
        half = 0.5 * getattr(self, "_stand_w", 0.0) / max(self.pelvis_z0, 0.05)      # §5.115 in a left turn the right foot walks the longer way
        return self._cap + (self._amp + self._amp2[1] * half * np.array([-1.0, 1.0])) * self._wave()

    def _wave(self):
        """Each foot (left, right) under its hip: -1 -> +1 while lifted, +1 -> -1 on the floor."""
        p = np.array([self.phase, (self.phase + 0.5) % 1.0])
        return np.where(p < self.SWING, -np.cos(np.pi * p / self.SWING), 1.0 - 2.0 * (p - self.SWING) / (1.0 - self.SWING))

    def _half_width(self):
        if self.walk_table:                          # feet apart sideways only: while walking they are also apart fore / aft
            return 0.5 * abs(self._foot_width())
        d = self.data
        return 0.5 * float(np.linalg.norm(d.xpos[self.foot_bodies[1]][:2] - d.xpos[self.foot_bodies[0]][:2]))

    def _update_shift(self):
        if self.catch:
            self._update_catch()
        if self.land_wide:
            self._update_out()
        if not self.shift_roll:
            return
        waiting = self._moving() and self._hold is not None
        want = self.SHIFT_MAX * (0.0 if not waiting else 1.0 if self._hold == 0 else -1.0)
        step = self.SHIFT_RATE * np.sqrt(9.81 / max(self.pelvis_z0, 0.05)) * DT_CTRL
        self._roll += float(np.clip(want - self._roll, -step, step))

    def _advance_phase(self):
        w0 = np.sqrt(9.81 / max(self.pelvis_z0, 0.05))
        T = self.STRIDE_T / w0
        if self._hold is None:
            new = self.phase + DT_CTRL / T
            side = 1 if self.phase < 0.5 <= new else 0 if new >= 1.0 else None     # which foot is about to lift
            if side is None:
                self.phase = new
                return
            self._hold, self._hold_t = side, 0.0
        goal = self.sway()[0]                                                      # - = right (left foot lifts next)
        if self._balance_side() * np.sign(goal) >= self.WEIGHT_FIRST * abs(goal):
            self.phase, self._hold = 0.5 * self._hold, None
            return
        self.phase = (0.5 if self._hold else 1.0) - 1e-6                           # wait: both feet stay down
        before, self._hold_t = self._hold_t, self._hold_t + DT_CTRL
        if int(self._hold_t / (T / 2)) > int(before / (T / 2)):
            self._steps_asked += 1                                                 # a step missed by waiting

    def sway(self):
        """§5.84 where the CoM should be sideways now (left +, m from the middle of the feet) and its speed (m/s), stepping
        in place: a pendulum's natural sway, toward the right foot while the left one is up and back. Same formula for all."""
        w0 = np.sqrt(9.81 / max(self.pelvis_z0, 0.05))
        T = self.STRIDE_T / w0
        half = self._half_width()
        A, th = half * (1.0 - 1.0 / np.cosh(w0 * T / 4)), 2 * np.pi * (self.phase - 0.5 * self.SWING)
        if self.weight_first and self._hold is not None:     # waiting: rest where the sway's balance point is at the lift
            th = -np.pi * self.SWING
            return (1 if self._hold else -1) * A * (np.cos(th) - np.sin(th) * 2 * np.pi / T / w0), 0.0
        return -A * np.cos(th), A * np.sin(th) * 2 * np.pi / T

    def step_table(self):
        """The table's joint changes now (rad, 13 policy joints, common convention): smooth 0 -> top -> 0 per lift."""
        out = np.zeros(13)
        if getattr(self, "walk", None) and self._moving():
            for j, idx in self._flex_idx().items():
                out[idx] = np.array([1.0, -1.0]) * self.STEP_TABLE[j] * self.step_bend()
            if self.walk_table:                    # forward = negative hip flexion, the ankle takes it back
                f = self._flex_idx()
                out[f["hip_pitch"]] -= np.array([1.0, -1.0]) * self.stride()
                out[f["ankle_pitch"]] += np.array([1.0, -1.0]) * self.stride()
        if self._roll:
            out[self._roll_idx()] = self._roll
        if self.land_wide:                         # + = foot to the left of the body, for both legs
            r = self._roll_idx()
            out[r[0]] += self._out[0]
            out[r[2]] -= self._out[1]
        if np.any(self._amp2):                     # §5.115 the same idea sideways (hip roll) and turning (hip yaw): + roll = foot to the left, + yaw = foot turned to the RIGHT, both legs, every robot
            import scene
            r, y = self._roll_idx(), [scene.POLICY_JOINTS.index(f"{s}_hip_yaw_joint") for s in ("left", "right")]
            out[[r[0], r[2]]] += self.side_gain * self._amp2[0] * self._wave()
            out[y] -= 0.9 * self._amp2[1] * self._wave()
        return out * self.formula

    def _roll_idx(self):
        import scene
        return [scene.POLICY_JOINTS.index(f"{s}_{j}_roll_joint") for s in ("left", "right") for j in ("hip", "ankle")]

    def _flex_idx(self):
        import scene
        J = scene.POLICY_JOINTS
        return {j: [J.index(f"{s}_{j}_joint") for s in ("left", "right")] for j in ("hip_pitch", "knee", "ankle_pitch")}

    def step_bend(self):
        """§5.80 how much each leg should be bent now (left, right), rad: a smooth 0 -> STEP_BEND -> 0 over its swing."""
        p = self.phase
        return np.array([np.sin(np.pi * p / self.SWING) if p < self.SWING else 0.0,
                         np.sin(np.pi * (p - 0.5) / self.SWING) if 0.5 <= p < 0.5 + self.SWING else 0.0]) * self.STEP_BEND

    def _step_reward(self, tilt2, dz, contact, foot_speed2, action):
        """§5.80 STEPPING IN PLACE v2, the same for every robot, in the common angle language (flexion: knee bent +,
        hip forward -; right-side pitch joints mirrored). Dense guide so random tries find it:
          + alive 1.0 (standing still under "step" must still beat falling)
          + 1.5 x exp(-err/0.05): hip+knee of BOTH legs vs the rhythm's pose = stand pose, swing leg bent by step_bend()
            (knee + bend, hip - bend/2); standing still matches it only between swings
          - 1.5 x share of body weight still on the foot that should be up (standing still: about -0.6 per step)
          + up to 1.5 for that foot really off the floor (4 % of leg length)
          costs: both feet up, tilted standing foot, drift, sliding feet, jerky moves, body sinking"""
        d, L = self.data, max(self.pelvis_z0, 0.05)
        c, swing = np.asarray(contact, bool), self._swing()
        up = np.exp(-tilt2 / 0.02)
        J, bend, side = self._flex_idx(), self.step_bend(), np.array([1.0, -1.0])
        flex = lambda q, j: side * self.sign[J[j]] * q[self.pol_qadr[J[j]]]
        err = float(np.sum((flex(d.qpos, "knee") - (flex(self.q_default, "knee") + bend)) ** 2)
                    + np.sum((flex(d.qpos, "hip_pitch") - (flex(self.q_default, "hip_pitch") - 0.5 * bend - (self.stride() if self.walk_table else 0.0))) ** 2))
        pose = 1.5 * self.formula * np.exp(-err / 0.05)
        load = self._foot_loads()
        loaded = float(sum(ld for ld, s in zip(load, swing) if s) / sum(load)) if swing.any() and sum(load) > 0 else 0.0
        lift = 0.0
        for i, b in enumerate(self.foot_bodies):
            if swing[i] and not c[i]:
                h = d.xpos[b][2] - self._foot_z0[i]                   # foot raised above where it stood
                lift += 1.5 * min(1.0, max(0.0, h) / (0.04 * L))
        stepway = 0.0
        if self.step_w:
            for i in range(2):
                if swing[i] and not self._sw_prev[i]:
                    self._step_way(i, True)
                elif swing[i] and self._stp[i] is not None:
                    stepway += self.step_w * self._step_way(i, False, not c[i])
                elif not swing[i]:
                    self._stp[i] = None
        com = 0.0
        if self.step_motion:                       # §5.84 CoM on its sway: toward the standing foot, not leaning fore / aft
            half = self._half_width() + 1e-6
            o = self._com_offset() - self._com_ref
            y, vy = self.sway()
            if self.weight_first:                  # §5.88 paid for the balance point, so it is the same before / during a lift
                off = (self._balance_side() - y - vy / np.sqrt(9.81 / L)) / (0.4 * half)
            else:
                off = (o[1] - y) / (0.2 * half)
            com = 1.5 * np.exp(-off ** 2 - (o[0] / (0.05 * L)) ** 2)
            if self.weight_first and self._hold is not None:
                # §5.90 waiting for the shift: no pay for the pose, at most 0.5 for how far the balance point has come.
                # (v4 stopped at 68 % of the shift, one short of the lift, and earned as much as real stepping.)
                pose, com = 0.0, 0.5 * float(np.clip(self._balance_side() / y, -1.0, 1.0)) * np.exp(-(o[0] / (0.05 * L)) ** 2)
        flight = 1.0 * float(not c.any())
        # §5.81 steps made / steps asked: in each swing window that foot must really leave the floor (> 1 % of leg length)
        for i, b in enumerate(self.foot_bodies):
            if swing[i] and not self._sw_prev[i]:
                self._steps_asked += 1
                self._sw_done[i] = False
            if swing[i] and not self._sw_done[i] and not c[i] and d.xpos[b][2] - self._foot_z0[i] > 0.01 * L:
                self._steps_made += 1
                self._sw_done[i] = True
        self._sw_prev = swing.copy()
        tilt_cost = 0.0
        for b, n, on in zip(self.foot_bodies, self._sole_n, c):
            if on:
                tilt = np.degrees(np.arccos(np.clip((d.xmat[b].reshape(3, 3) @ n)[2], -1.0, 1.0)))
                tilt_cost += min(1.0, max(0.0, tilt - 5.0) / 10.0)
        drift = float(np.sum(self._body_velocity()[:2] ** 2)) / 0.01          # body units: 0.1 -> cost 1
        speed = 0.0
        if self.walk_table:                        # §5.97 follow the speed: mean over half a stride, a body always sways within a step
            e = self._v_avg - self.cmd
            drift = (e[0] ** 2 + e[1] ** 2) / 0.01 + e[2] ** 2 / 0.04
            if self.walk_dirs:                         # §5.115 the pay of §5.111 for every asked direction; moving in a direction that was not asked costs
                got = np.array([self._v_avg[0], self._v_slow[1], self._v_slow[2]])        # sideways and turn sway within a stride: slow mean
                off, want = got - self.cmd, np.abs(self.cmd)
                late = off * np.sign(self.cmd) < 0
                share = np.clip(1.0 - np.abs(off) / np.maximum(want, np.where(late, (0.025, 0.015, 0.05), (0.05, 0.03, 0.08))), -0.5, 1.0)
                on = want > 0
                if not on.any():
                    on[0] = True
                speed = up * float((2.0 + 1.5 * (1.0 - self.formula)) * share[on].mean() + 0.5 * (share[~on] - 1.0).sum())
            elif self.speed_line and self.hold_speed:     # §5.111 1 at the asked speed, straight down on both sides, below 0 when moving the wrong way
                want, late = abs(self.cmd[0]), e[0] * np.sign(self.cmd[0]) < 0
                speed = (2.0 + 1.5 * (1.0 - self.formula)) * up * float(np.clip(1.0 - abs(e[0]) / max(want, 0.025 if late else 0.05), -0.5, 1.0))
            elif self.speed_line and self.cmd[0] != 0:    # §5.98 a straight line: pay = share of the asked speed reached (too fast costs the same way)
                share = self._v_avg[0] / self.cmd[0]
                speed = (2.0 + 1.5 * (1.0 - self.formula)) * up * float(np.clip(share if share <= 1.0 else 1.0 - abs(e[0]) / max(abs(self.cmd[0]), 0.05), 0.0, 1.0))
            elif np.any(self.cmd):
                speed = 2.0 * up * np.exp(-(e[0] ** 2 + e[1] ** 2) / 0.0025)
        straight = 0.0
        if self.straight:                          # 1 when it keeps its heading, straight down to -0.5 (a turn of 0.03 = ~50 deg in 10 s); sideways counts half
            off = np.abs(self._v_slow - self.cmd)
            straight = self.straight * up * float(np.clip(1.0 - off[2] / 0.03, -0.5, 1.0) + 0.5 * np.clip(1.0 - off[1] / 0.03, -0.5, 1.0))
        slip = float(np.sum(c * foot_speed2)) / (9.81 * L)
        smooth = float(np.sum((action - getattr(self, "_last_walk_act", action)) ** 2))
        # §5.116 the look of the walk, the same for every robot. Feet: free up to 3 % of leg length wider than its own stand pose, plus the
        # way a sideways step or a catching step needs; full cost 10 % further out.
        wide = 0.0
        if self.feet_w:
            free = self._stand_w + (0.03 + 2.0 * 0.9 * abs(self._amp2[0])) * L + 0.9 * L * float(np.max(self._out)) * bool(np.any(self._ve))
            wide = float(np.clip((abs(self._foot_width()) - free) / (0.10 * L), 0.0, 1.0))
        self._last_walk_act = np.array(action, copy=True)
        alive = 1.0
        if self.wait_free and self._hold is not None:     # §5.93 waiting earns only the shift's progress, for half a stride
            alive = pose = speed = 0.0
            straight = min(straight, 0.0)
            com = com if self._hold_t < 0.5 * self.STRIDE_T * np.sqrt(L / 9.81) else 0.0
        self._walk_terms = dict(alive=alive, speed=speed, straight=straight, pose=up * pose, loaded=-1.5 * loaded, lift=up * lift, com=up * com, both_up=-flight,
                                tilt=-0.5 * tilt_cost, drift=-0.5 * min(drift, 2.0), slip=-2.0 * min(slip, 1.0),
                                smooth=-0.02 * smooth, height=-2.0 * dz ** 2 / 0.01, stepway=up * stepway, feet=-self.feet_w * wide)
        return sum(self._walk_terms.values())

    def _walk_reward(self, tilt2, dz, contact, first_contact, air_before, foot_speed2, action):
        """§5.77 walking reward (non-zero command), the same for every robot, body units:
        follow the commanded speed (2.0) and turn rate (1.0); upright (0.5); steps that stay in the air 0.2-0.5 s
        (1.0 per landing, like legged_gym's feet-air-time); every foot on the ground flat (cost when tilted > 5 deg,
        no landing on the foot's edge); feet on the ground do not slide; smooth actions."""
        v = self._body_velocity()
        e_lin = np.sum((v[:2] - self.cmd[:2]) ** 2)
        e_yaw = (v[2] - self.cmd[2]) ** 2
        up = np.exp(-tilt2 / 0.02)
        sig = 0.01 if self.walk.get("clock") else 0.003            # §5.78: wider, so a slow first shuffle pays too
        track = 2.0 * np.exp(-e_lin / sig) + 1.0 * np.exp(-e_yaw / 0.02)
        L = max(self.pelvis_z0, 0.05)
        t_unit = np.sqrt(L / 9.81)                                       # a step lasts ~1 body time unit
        air = float(np.sum(first_contact * np.clip(air_before - 0.6 * t_unit, -0.6 * t_unit, 0.9 * t_unit))) / t_unit
        d, tilt_cost = self.data, 0.0
        for b, n, on in zip(self.foot_bodies, self._sole_n, contact):
            if on:
                tilt = np.degrees(np.arccos(np.clip((d.xmat[b].reshape(3, 3) @ n)[2], -1.0, 1.0)))
                tilt_cost += min(1.0, max(0.0, tilt - 5.0) / 10.0)
        slip = float(np.sum(contact * foot_speed2)) / (9.81 * L)
        smooth = float(np.sum((action - getattr(self, "_last_walk_act", action)) ** 2))
        self._last_walk_act = np.array(action, copy=True)
        gait = 0.0
        if self.walk.get("clock"):                                  # §5.78: feet follow the rhythm (+1 per foot that does)
            gait = 1.0 * float(np.sum(np.asarray(contact, bool) != self._swing()))
        self._walk_terms = dict(upright=0.5 * up, speed=up * 2.0 * np.exp(-e_lin / sig), turn=up * np.exp(-e_yaw / 0.02),
                                air=1.0 * air, rhythm=up * gait, tilt=-0.5 * tilt_cost, slip=-2.0 * min(slip, 1.0),
                                smooth=-0.02 * smooth, height=-2.0 * dz ** 2 / 0.01)   # for diagnostics only
        return (0.5 * up + up * track + 1.0 * air + up * gait - 0.5 * tilt_cost - 2.0 * min(slip, 1.0)
                - 0.02 * smooth - 2.0 * dz ** 2 / 0.01)

    def set_angle_language(self, on=True):
        """§5.60: common angle language. The policy sees every joint as an ABSOLUTE angle on one shared scale,
        180 deg = straight (value 1.0 = angle/180 deg + 1), same sign convention on every robot, instead of the
        offset from that robot's own stand pose. Actions stay offsets from the stand pose (the middle)."""
        self.angle_language = bool(on)

    def set_foot_level(self, gain=0.5, cap=0.5, roll_only=False):
        """§5.59: built-in foot levelling, the same rule on every robot (like a real humanoid's ankle controller): while a
        foot touches the floor, its ankle joints (pitch, and roll where the robot has it) are turned so the sole lies flat
        on the ground. Each control step it measures the sole's tilt (vs the sole at the stand pose), maps it to ankle
        angles through the foot's rotational Jacobian and adds gain x that correction to an offset on the ankle targets
        (limit +-cap rad; the trainer can ramp the cap up so policies adapt gradually). Anti-wind-up: while an ankle is more than ~3 deg from its target (its motor can't turn the
        loaded foot) its offset is not allowed to grow - without this G1 tipped over; a small cap instead (+-0.15 rad)
        left N1 and G1 tilted. A lifted foot's offset fades out. Runs under the policy; foot shape does not matter."""
        self.foot_level, self.foot_cap, self.level_roll_only = float(gain), float(cap), bool(roll_only)

    def _level_feet(self, target):
        m, d = self.model, self.data
        if getattr(self, "_lvl_off", None) is None:            # cleared at every reset
            self._lvl_off = np.zeros(m.nu)
        on = self._foot_contacts()
        jr = np.zeros((3, m.nv))
        for i, (b, n) in enumerate(zip(self.foot_bodies, self._sole_n)):
            side = ("left", "right")[i]
            idx = [scene.POLICY_JOINTS.index(f"{side}_{j}_joint")
                   for j in (("ankle_roll",) if getattr(self, "level_roll_only", False) else ("ankle_pitch", "ankle_roll"))]
            idx = [k for k in idx if self.valid[k]]
            acts, dofs = self.pol_act[idx], self.pol_vadr[idx]
            if not on[i]:
                self._lvl_off[acts] *= 0.9
                continue
            nw = d.xmat[b].reshape(3, 3) @ n                       # sole normal in the world
            err = np.cross(nw, [0.0, 0.0, 1.0])                    # rotation (axis * sin tilt) that makes it flat
            mujoco.mj_jacBody(m, d, None, jr, b)
            dq = np.linalg.lstsq(jr[:, dofs], err, rcond=None)[0]
            old = self._lvl_off[acts]
            new = old + self.foot_level * dq
            behind = np.abs(target[acts] + old - d.qpos[self.pol_qadr[idx]]) > 0.05   # ankle not keeping up (> ~3 deg)
            new = np.where(behind & (np.abs(new) > np.abs(old)), old, new)              # anti-wind-up: don't grow then
            self._lvl_off[acts] = np.clip(new, -self.foot_cap, self.foot_cap)
        lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
        lim = m.actuator_ctrllimited.astype(bool)
        out = target + self._lvl_off
        out[lim] = np.clip(out[lim], lo[lim], hi[lim])
        return out

    def set_stand_weights(self, up=0.3, quiet=2.5):
        """§5.58: pay for just being up (default 0.3/step) and for quiet standing (default 2.5/step), so the flat-feet
        bonus (set_flat_feet) can be made the bigger part of standing pay."""
        self.w_up, self.w_quiet = float(up), float(quiet)

    def set_step_recovery(self, free_s=2.0, ramp_s=1.0, cp_w=2.0, tilt_w=1.0, v2=False, td_w=10.0, air_w=0.5):
        """§5.75: teach recovery STEPS after a shove, the same rule for every robot.
        - the recovery window after a real shove is longer: free_s with no quiet-standing rules (feet in place, still,
          flat-sole, even-weight), then quiet standing ramps back in over ramp_s
        - capture-point reward (cp_w per step, in the window): the body's capture point (where it must step to stop:
          CoM + CoM velocity x sqrt(CoM height / g)) close to a foot that is on the ground, scale 0.15 x leg length;
          a step that lands under the falling body pays
        - flat landing (tilt_w): a foot on the ground tilted more than 5 deg from flat costs up to tilt_w per step,
          so a recovery step never lands on the edge of the foot (inward roll)"""
        self.step_rec = dict(free=int(free_s / DT_CTRL), ramp=int(ramp_s / DT_CTRL), cp_w=float(cp_w), tilt_w=float(tilt_w),
                             v2=bool(v2), td_w=float(td_w), air_w=float(air_w))

    def _recovery_terms(self, contact, settled=0.0, up=1.0):
        """§5.76: v2 = reward the LANDING spot (a one-off bonus when a foot touches down after a shove, by how close it
        lands to the capture point) + a cost for hanging on one leg (> 0.4 s with a foot in the air after a shove);
        v1 (§5.75) paid any grounded foot near the capture point, which feet that never moved also earned."""
        c = np.asarray(contact, bool)
        prev = getattr(self, "_rec_prev", None)
        if prev is None or self.steps <= 1:
            prev, self._air = c.copy(), np.zeros(2)
        self._air = np.where(c, 0.0, self._air + DT_CTRL)
        self._rec_prev = c.copy()
        if settled >= 1.0:
            return 0.0
        if self.step_rec.get("v2"):
            d, L = self.data, max(self.pelvis_z0, 0.05)
            com, vel = d.subtree_com[1], d.qvel[0:3]
            cp = com[:2] + vel[:2] * np.sqrt(max(com[2], 0.05) / 9.81)
            bonus = 0.0
            for i, b in enumerate(self.foot_bodies):
                if c[i] and not prev[i]:                    # this foot just landed
                    bonus += self.step_rec["td_w"] * float(np.exp(-(np.linalg.norm(cp - d.xpos[b][:2]) / (0.15 * L)) ** 2))
            one_leg = self.step_rec["air_w"] * float(np.any(self._air > 0.4))
            tilt_cost = 0.0
            for b, n, on in zip(self.foot_bodies, self._sole_n, c):
                if on:
                    tilt = np.degrees(np.arccos(np.clip((d.xmat[b].reshape(3, 3) @ n)[2], -1.0, 1.0)))
                    tilt_cost += min(1.0, max(0.0, tilt - 5.0) / 10.0)
            return up * bonus - one_leg - (1.0 - settled) * self.step_rec["tilt_w"] * tilt_cost / 2.0
        return (1.0 - settled) * up * self._recovery_terms_v1(contact)

    def _recovery_terms_v1(self, contact):
        d = self.data
        com, vel = d.subtree_com[1], d.qvel[0:3]          # pelvis velocity (world frame) ~ the body's velocity
        L = max(self.pelvis_z0, 0.05)
        cp = com[:2] + vel[:2] * np.sqrt(max(com[2], 0.05) / 9.81)
        feet = [d.xpos[b][:2] for b, c in zip(self.foot_bodies, contact) if c]
        cp_term = 0.0
        if feet:
            dist = min(np.linalg.norm(cp - f) for f in feet)
            cp_term = self.step_rec["cp_w"] * float(np.exp(-(dist / (0.15 * L)) ** 2))
        tilt_cost = 0.0
        for b, n, c in zip(self.foot_bodies, self._sole_n, contact):
            if c:
                tilt = np.degrees(np.arccos(np.clip((d.xmat[b].reshape(3, 3) @ n)[2], -1.0, 1.0)))
                tilt_cost += min(1.0, max(0.0, tilt - 5.0) / 10.0)
        return cp_term - self.step_rec["tilt_w"] * tilt_cost / 2.0

    def set_even_weight(self, weight=1.5, share_sigma=0.5, side_sigma=0.1):
        """§5.70: one rule for every robot - while standing quietly, pay up to `weight` per step for (a) the same weight
        on both feet (right-foot share 50 %; a 70/30 split keeps 60 %, all on one foot 0) times (b) the centre of mass in the
        middle between the feet (falls to 0 at 0.1 x leg length off). Straight lines, so even a robot far off-centre
        is paid a little more for every step toward even. Fixes the policy's habit of leaning right."""
        self.even_w, self.even_share_s, self.even_side_s = float(weight), float(share_sigma), float(side_sigma)

    def _evenness(self):
        load = self._foot_loads()
        if sum(load) <= 0:
            return 0.0
        return self._evenness_of(load)

    def _foot_loads(self):
        """Floor push on each foot (left, right), newtons."""
        m, d = self.model, self.data
        load, f6 = [0.0, 0.0], np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g = c.geom2 if c.geom1 == self.floor_id else c.geom1 if c.geom2 == self.floor_id else None
            if g is None:
                continue
            for s in (0, 1):
                if g in self.foot_geoms[s]:
                    mujoco.mj_contactForce(m, d, i, f6)
                    load[s] += abs(f6[0])
        return load

    def _evenness_of(self, load):
        d = self.data
        share = load[1] / sum(load)
        fl, fr = d.xpos[self.foot_bodies[0]], d.xpos[self.foot_bodies[1]]
        across = fl - fr
        side = (d.subtree_com[1] - (fl + fr) / 2) @ across / max(np.linalg.norm(across), 1e-6)
        L = max(self.pelvis_z0, 0.05)
        return float(max(0.0, 1.0 - abs(share - 0.5) / self.even_share_s) * max(0.0, 1.0 - abs(side) / (self.even_side_s * L)))

    def set_flat_feet(self, sigma_deg=5.0, weight=0.5):
        """§5.57: once settled, both feet down and still, pay weight * exp(-(tiltL^2 + tiltR^2) / 2 sigma^2) per step, tilt =
        each sole's angle from flat (vs its own stand pose). Standing on the feet's edges (Apollo, N1, G1) earns ~0."""
        self.flat_sigma, self.flat_w = np.radians(float(sigma_deg)), float(weight)

    def set_push_calm(self, calm):
        """§5.55: per robot {base: (first_s, gap_s)}: no shove in the first `first_s` seconds of an episode and at
        least `gap_s` seconds between shoves, so the robot first learns to stand and settles before the next one."""
        self.push_calm = {b: (float(a), float(g)) for b, (a, g) in calm.items()}

    def set_knee_bend(self, min_bend=0.3, weight=0.5):
        """§5.54: once settled, both feet down and upright, pay up to `weight` per step for knees bent >= `min_bend`
        rad (both knees averaged, linear below). A bonus, so standing with straight knees still pays > 0."""
        self.knee_min, self.knee_w = float(min_bend), float(weight)

    def set_feet_fix(self, slide=0.0, spread=0.0):
        self.w_slide, self.w_spread = float(slide), float(spread)

    def set_posture_weights(self, width=1.0, toe=1.0, twist=1.0):
        self.w_width, self.w_toe, self.w_twist = float(width), float(toe), float(twist)

    def _apply_bad_stance(self, rng):
        """Start the episode already twisted / wide / staggered, so it practises correcting it.
        Offsets are canonical (same meaning on every robot); feet are then put back on the floor."""
        m, d = self.model, self.data
        off = np.zeros(len(scene.POLICY_JOINTS))
        J = scene.POLICY_JOINTS.index
        twist = rng.choice([-1, 1]) * rng.uniform(0.2, 0.55)          # both hip yaws the same way
        off[J("left_hip_yaw_joint")] = off[J("right_hip_yaw_joint")] = twist
        off[J("waist_yaw_joint")] = rng.choice([-1, 1]) * rng.uniform(0.0, 0.55)
        wide = rng.uniform(0.0, self.bad_wide_max)                    # hip roll outward on both legs
        off[J("left_hip_roll_joint")], off[J("right_hip_roll_joint")] = wide, -wide
        if self.bad_flat:   # feet planted wide and flat, like after recovery steps (robots without ankle roll: no-op)
            off[J("left_ankle_roll_joint")], off[J("right_ankle_roll_joint")] = -wide, wide
        stag = rng.uniform(-0.15, 0.15)                                # one foot ahead
        off[J("left_hip_pitch_joint")], off[J("right_hip_pitch_joint")] = stag, stag
        d.qpos[self.pol_qadr] += self.valid * self.sign * off
        d.qpos[self.pol_qadr] = np.clip(d.qpos[self.pol_qadr], m.jnt_range[m.actuator_trnid[self.pol_act, 0], 0],
                                        m.jnt_range[m.actuator_trnid[self.pol_act, 0], 1])
        mujoco.mj_kinematics(m, d)                                    # put the lowest foot point on the floor
        feet = [g for side in self.foot_geoms for g in side]
        d.qpos[2] += 0.001 - min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in feet)

    def set_yaw_still(self, w):
        self.yaw_still_w = float(w)

    def set_quiet_frac(self, frac):
        self.quiet_frac = float(frac)

    def _stance(self):
        """Feet relative to the pelvis: (width, fore-aft offset, left foot yaw, right foot yaw)."""
        d = self.data
        R = d.xmat[1].reshape(3, 3)
        pl, pr = (R.T @ (d.xpos[b] - d.xpos[1]) for b in self.foot_bodies)
        yaw = [np.arctan2(*(R.T @ d.xmat[b].reshape(3, 3)[:, 0])[[1, 0]]) for b in self.foot_bodies]
        return np.array([abs(pl[1] - pr[1]), pl[0] - pr[0], yaw[0], yaw[1]])

    def _posture_terms(self, calm, gradual=False, pen_scale=1.0, use_grace=True):
        """task="recover3": when calm, stand *properly* (from stance_quality.py, TRAINING_LOG §5.15):
        feet at their normal width, side by side, pointing forward; legs untwisted; on the spot."""
        st, st0 = self._stance(), self._stance0
        width = np.exp(-((st[0] - st0[0]) ** 2) / 0.003)                   # ~5 cm tolerance
        side_by_side = np.exp(-((st[1] - st0[1]) ** 2) / 0.003)
        feet_fwd = np.exp(-((st[2] - st0[2]) ** 2 + (st[3] - st0[3]) ** 2) / 0.05)   # ~9 deg each
        yaw_j = [scene.POLICY_JOINTS.index(j) for j in ("left_hip_yaw_joint", "right_hip_yaw_joint", "waist_yaw_joint")]
        d = self.data
        twist = np.sum((self.valid * (d.qpos[self.pol_qadr] - self.q_default[self.pol_qadr]))[yaw_j] ** 2)
        untwisted = np.exp(-twist / 0.03)
        home = np.exp(-np.sum((d.qpos[0:2] - self.home_xy) ** 2) / 0.01)    # ~10 cm
        self.last_posture = float((width + side_by_side + feet_fwd + untwisted + home) / 5)
        bonus = 0.5 * width + 0.5 * side_by_side + 0.5 * feet_fwd + 0.5 * untwisted + 0.3 * home
        if not gradual:
            return calm * bonus
        # recover4: the tight bonuses above are ~0 far from the target (no learning signal), so add
        # penalties that grow steadily with the error — always a direction to improve.
        yaw_err = np.sum(np.abs((self.valid * (d.qpos[self.pol_qadr] - self.q_default[self.pol_qadr]))[yaw_j]))
        foot_err = abs(st[2] - st0[2]) + abs(st[3] - st0[3])
        width_err = abs(st[0] - st0[0]) + abs(st[1] - st0[1])
        self.last_posture_err = (float(yaw_err), float(foot_err), float(width_err))
        # grace period: free to step for 1 s after a push, then posture ramps in over the next 1 s
        settled = np.clip((self.steps - self.last_push_step - 50) / 50.0, 0.0, 1.0)
        if pen_scale != 1.0:      # posture v3: caller applies its own gate
            bonus += (self.w_width - 1.0) * 0.5 * width        # extra width bonus when w_width > 1
            return bonus - pen_scale * (0.5 * yaw_err + 0.5 * foot_err + 3.0 * self.w_width * width_err)
        return calm * settled * (bonus - 0.5 * yaw_err - 0.5 * foot_err - 3.0 * width_err)

    def _posture_v3_terms(self, contact):
        """task="recover5" (posture v3, TRAINING_LOG §5.17): close the recover4 loophole.

        Gate = time since the last push only (off for 1 s after a push, ramps in over the next 1 s;
        fully on in push-free stretches) — the policy can't avoid it by moving. When settled:
          * posture: bonuses + half-strength gradual penalties (twist, toe-out, width/stagger);
          * stillness: penalize pelvis speed, spinning and lifting a foot (no marching in place).
        """
        settled = np.clip((self.steps - self.last_push_step - 50) / 50.0, 0.0, 1.0)
        bonus_and_pen = self._posture_terms(1.0, gradual=True, pen_scale=0.5)
        d = self.data
        still_pen = (2.0 * np.linalg.norm(d.qvel[0:2])          # wandering / marching
                     + self.yaw_still_w * abs(d.qvel[5])        # spinning / slow turning (yaw rate)
                     + 0.5 * (1.0 - self.step_wrong) * float(not contact.all()))   # foot in the air (free for a corrective step)
        self.last_still_pen = float(still_pen)
        return settled * (bonus_and_pen - still_pen)

    def _stance_err(self):
        """How far the feet are from their proper place (m): width + stagger + 0.1 m per rad of foot yaw."""
        st, st0 = self._stance(), self._stance0
        return float(abs(st[0] - st0[0]) + abs(st[1] - st0[1]) + 0.1 * (abs(st[2] - st0[2]) + abs(st[3] - st0[3])))

    def _corrective_step_terms(self, contact, first_contact):
        """task="recover7": a deliberate step to put the feet back (TRAINING_LOG §5.25).

        After a shove the recovery policy can leave the feet 25-35 cm too wide; with the posture-v3 stillness
        penalties a stand policy can then only creep them back. Here, once settled after a push:
          * when the stance is clearly wrong (error 4 -> 10 cm), lifting a foot is no longer penalised;
          * a step (> 0.1 s in the air) that lands nearer the proper foot place earns up to +1 per 10 cm,
            a step that makes it worse costs up to -0.5.
        """
        err = self._stance_err()
        self.step_wrong = float(np.clip((err - 0.04) / 0.06, 0.0, 1.0))
        just_lifted = (~contact) & (self.air_time == 0)
        self.lift_err = np.where(just_lifted, err, self.lift_err)
        landed = first_contact & (self.air_time > 0.1)
        settled = np.clip((self.steps - self.last_push_step - 50) / 50.0, 0.0, 1.0)
        gain = np.clip(10.0 * (self.lift_err - err), -0.5, 1.0)
        return float(settled * np.sum(landed * gain))

    def _untwist_terms(self):
        """task="recover6": strong, always-informative reward for an untwisted stance (TRAINING_LOG §5.18).

        Posture v1-v3 never moved the ~28 deg hip-yaw / waist twist: their twist bonus was ~0 that far
        out and the penalties were weak. Here: a wide bonus (still rewards partial correction at 30 deg)
        plus a steady per-radian penalty, for hip yaw + waist yaw and for feet pointing forward.
        Full strength once settled after a push; 25% strength even during recovery, so the policy learns
        that twisting isn't needed to recover.
        """
        d = self.data
        settled = np.clip((self.steps - self.last_push_step - 50) / 50.0, 0.0, 1.0)
        gate = 0.25 + 0.75 * settled
        yaw_j = [scene.POLICY_JOINTS.index(j) for j in ("left_hip_yaw_joint", "right_hip_yaw_joint", "waist_yaw_joint")]
        dev = (self.valid * (d.qpos[self.pol_qadr] - self.q_default[self.pol_qadr]))[yaw_j]
        twist = float(np.sum(np.abs(dev)))                          # rad, summed over 3 joints
        st, st0 = self._stance(), self._stance0
        toe = abs(st[2] - st0[2]) + abs(st[3] - st0[3])             # rad, both feet
        self.last_twist = (twist, toe)
        return gate * (self.w_twist * (1.0 * np.exp(-twist ** 2 / 0.5) - 0.75 * twist)
                       + self.w_toe * (0.5 * np.exp(-toe ** 2 / 0.5) - 0.5 * toe))

    def _torque_aware_terms(self, torque, dz, disturbed):
        """task="recover2": fit the recovery to the motors (from the fall study, TRAINING_LOG §5.12).

        * effort penalty: motors above 80% of their (possibly randomized) torque limit cost reward,
          quadratically up to -1.0 per motor at 100% — discourages lunges that overload weak joints;
        * stay tall while stepping: when disturbed, reward pelvis height near stand height and
          penalize sinking more than 6 cm below it (the way Asimov fell: 48 of 50 falls by sinking).
        """
        lim = np.maximum(np.abs(self.model.actuator_forcerange[self.pol_act, 1]), 1e-6)
        load = self.valid * np.abs(torque) / lim
        effort = np.sum(np.clip((load - 0.8) / 0.2, 0.0, 1.0) ** 2)
        self.last_effort = float(effort)
        sink = max(0.0, -dz - 0.06)
        return (- 1.0 * effort
                + 0.5 * disturbed * np.exp(-dz ** 2 / 0.002)
                - 5.0 * disturbed * sink)

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        self._renderer.update_scene(self.data, camera="side_camera")
        return self._renderer.render()
