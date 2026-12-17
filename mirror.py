"""Left/right mirror of the policy's observation history and actions (canonical joint space).

Checked on all 6 training robots from the joint axes (scratch mirror_check): in canonical space every
left<->right leg joint pair and the waist yaw mirror with sign -1. Base vectors in the pelvis frame:
gravity / linear velocity (polar) flip y; angular velocity (axial) flips x and z.

Frame (75): gravity 3 | ang_vel 3 | lin_vel 3 | dz 1 | q 13 | qvel 13 | last_action 13 | torque 13 | err 13
"""
import numpy as np
import torch

FRAME = 75
JOINT_PERM = list(range(6, 12)) + list(range(0, 6)) + [12]     # swap left/right legs, waist stays
JOINT_BLOCKS = (10, 23, 36, 49, 62)


def _frame_map(frame=FRAME):
    """frame = 78 when the walking command (forward, sideways, turn) ends each frame (§5.77): mirrored = (+, -, -)."""
    perm, sign = np.arange(frame), np.ones(frame, np.float32)
    if frame >= FRAME + 3:
        sign[FRAME:FRAME + 3] = [1.0, -1.0, -1.0]
    if frame == FRAME + 5:                     # §5.78 stride clock: left <-> right = half a stride -> (sin, cos) x -1
        sign[FRAME + 3:FRAME + 5] = [-1.0, -1.0]
    sign[0:10] = [1, -1, 1, -1, 1, -1, 1, -1, 1, 1]               # gravity, ang_vel, lin_vel, dz
    for s in JOINT_BLOCKS:
        perm[s:s + 13] = s + np.array(JOINT_PERM)
        sign[s:s + 13] = -1.0
    return perm, sign


def obs_map(obs_dim, frame=FRAME):
    """(perm, sign) so that mirrored = obs[..., perm] * sign, for a history of whole frames."""
    assert obs_dim % frame == 0, obs_dim
    p, s = _frame_map(frame)
    n = obs_dim // frame
    perm = np.concatenate([p + k * frame for k in range(n)])
    return perm, np.tile(s, n)


ACT_PERM, ACT_SIGN = np.array(JOINT_PERM), -np.ones(13, np.float32)


def _q_mask(obs_dim, frame=FRAME):
    """True on the joint-angle slots (q block of every frame)."""
    m = np.zeros(obs_dim, bool)
    for k in range(obs_dim // frame):
        m[k * frame + 10:k * frame + 23] = True
    return m


def mirror_obs_np(o, angle_language=False, frame=FRAME):
    """angle_language (§5.71): joint angles are absolute there, v = canonical angle / pi + 1 (1.0 = straight, 0 = joint
    missing), so a mirrored angle is 2 - v, not -v; a missing joint (0) stays 0."""
    perm, sign = obs_map(o.shape[-1], frame)
    out = o[..., perm] * sign
    if angle_language:
        q, src = _q_mask(o.shape[-1], frame), o[..., perm]
        out[..., q] = np.where(src[..., q] != 0, 2.0 - src[..., q], 0.0)
    return out


def mirror_act_np(a):
    return a[..., ACT_PERM] * ACT_SIGN


class Mirror:
    """Torch version for the trainer (raw, un-normalized observations)."""
    def __init__(self, obs_dim, frame=FRAME):
        p, s = obs_map(obs_dim, frame)
        self.op, self.os = torch.tensor(p), torch.tensor(s)
        self.ap, self.as_ = torch.tensor(ACT_PERM), torch.tensor(ACT_SIGN)

    def obs(self, o):
        return o[..., self.op] * self.os

    def act(self, a):
        return a[..., self.ap] * self.as_
