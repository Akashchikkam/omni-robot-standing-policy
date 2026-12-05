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


def _frame_map():
    perm, sign = np.arange(FRAME), np.ones(FRAME, np.float32)
    sign[0:10] = [1, -1, 1, -1, 1, -1, 1, -1, 1, 1]               # gravity, ang_vel, lin_vel, dz
    for s in JOINT_BLOCKS:
        perm[s:s + 13] = s + np.array(JOINT_PERM)
        sign[s:s + 13] = -1.0
    return perm, sign


def obs_map(obs_dim):
    """(perm, sign) so that mirrored = obs[..., perm] * sign, for a history of whole frames."""
    assert obs_dim % FRAME == 0, obs_dim
    p, s = _frame_map()
    n = obs_dim // FRAME
    perm = np.concatenate([p + k * FRAME for k in range(n)])
    return perm, np.tile(s, n)


ACT_PERM, ACT_SIGN = np.array(JOINT_PERM), -np.ones(13, np.float32)


def mirror_obs_np(o):
    perm, sign = obs_map(o.shape[-1])
    return o[..., perm] * sign


def mirror_act_np(a):
    return a[..., ACT_PERM] * ACT_SIGN


class Mirror:
    """Torch version for the trainer (raw, un-normalized observations)."""
    def __init__(self, obs_dim):
        p, s = obs_map(obs_dim)
        self.op, self.os = torch.tensor(p), torch.tensor(s)
        self.ap, self.as_ = torch.tensor(ACT_PERM), torch.tensor(ACT_SIGN)

    def obs(self, o):
        return o[..., self.op] * self.os

    def act(self, a):
        return a[..., self.ap] * self.as_
