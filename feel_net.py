"""History encoder: turns the last ~0.5 s of "feelings" into a short body-sense vector.

Observation layout (from stand_env with history>1): [current frame | past frames, newest first],
each frame = 49 base features (+ 26 feel features when feel=True).

Output = [current frame, 32-number latent from a small 1-D conv over the past frames].
The policy/value MLPs sit on top of that. Nothing here is told which robot it is —
the latent is learned end-to-end from PPO's reward (like the adaptation module in RMA,
but trained directly).
"""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class HistoryEncoder(BaseFeaturesExtractor):
    def __init__(self, observation_space, frame_dim, history, latent_dim=32):
        super().__init__(observation_space, features_dim=frame_dim + latent_dim)
        self.frame_dim, self.history = frame_dim, history
        n_past = history - 1
        self.conv = nn.Sequential(
            nn.Conv1d(frame_dim, 32, kernel_size=1), nn.ELU(),                        # compress each frame
            nn.Conv1d(32, 32, kernel_size=3, stride=2, padding=1), nn.ELU(),          # look across time
        )
        with torch.no_grad():
            n_out = self.conv(torch.zeros(1, frame_dim, n_past)).numel()
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(n_out, latent_dim), nn.ELU())

    def forward(self, obs):
        cur = obs[:, :self.frame_dim]
        past = obs[:, self.frame_dim:].reshape(obs.shape[0], self.history - 1, self.frame_dim)
        latent = self.head(self.conv(past.transpose(1, 2)))
        return torch.cat([cur, latent], dim=1)


class PrivEncoder(BaseFeaturesExtractor):
    """RMA teacher front-end: obs = [base frame, privileged body info] -> [base frame, body code z].

    z (8 numbers) is the teacher's compressed "who am I" code. The student later learns to
    produce the same z from feel history alone, so privileged info is never needed at run time.
    """
    def __init__(self, observation_space, base_dim, priv_dim, z_dim=8):
        super().__init__(observation_space, features_dim=base_dim + z_dim)
        self.base_dim = base_dim
        self.enc = nn.Sequential(nn.Linear(priv_dim, 32), nn.ELU(), nn.Linear(32, z_dim))

    def body_code(self, obs):
        return self.enc(obs[:, self.base_dim:])

    def forward(self, obs):
        return torch.cat([obs[:, :self.base_dim], self.body_code(obs)], dim=1)
