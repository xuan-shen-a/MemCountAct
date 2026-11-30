"""Learned visual button observations and explicit, causal event bookkeeping.

No simulator state, instruction K, elapsed time, or action index is accepted by
the observer. Simulator labels belong in the data preparation script only.
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CAMERAS = ('front', 'left_shoulder', 'right_shoulder', 'wrist')
SKILLS = ('move_to_center', 'press_once', 'return_block')


class VisualButtonObserver(nn.Module):
    """Shared RGB-D encoder, four-view fusion and causal recurrent state."""
    def __init__(self, hidden=96, use_proprio=True):
        super().__init__()
        self.hidden = hidden
        self.use_proprio = use_proprio
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(6, 48), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)))
        self.fusion = nn.Sequential(nn.Linear(4 * 48 * 16 + (8 if use_proprio else 0), hidden), nn.SiLU())
        self.recurrent = nn.GRU(hidden, hidden, batch_first=True)
        self.state = nn.Linear(hidden, 2)  # released / pressed, never total count
        self.displacement = nn.Linear(hidden, 1)  # auxiliary training target, mm

    def forward(self, rgbd, proprio=None, hidden=None):
        # B,T,V,4,H,W. All normalizations are identical offline and online.
        b, t, views, channels, height, width = rgbd.shape
        if views != 4 or channels != 4:
            raise ValueError('Expected four original RGB-D views')
        z = self.encoder(rgbd.reshape(b * t * views, channels, height, width))
        z = z.reshape(b, t, -1)
        if self.use_proprio:
            if proprio is None or proprio.shape != (b, t, 8):
                raise ValueError('Expected measured tip pose and gripper opening, not task metadata')
            z = torch.cat((z, proprio.to(z)), dim=-1)
        z = self.fusion(z)
        z, hidden = self.recurrent(z, hidden)
        return self.state(z), self.displacement(z).squeeze(-1), hidden


def encode_rgbd(rgb, depth_mm):
    """uint8 RGB + uint16 depth in 0.1mm units -> RGB[-1,1], metric depth/2."""
    rgb = torch.as_tensor(rgb).float() / 127.5 - 1
    depth = torch.as_tensor(depth_mm).float() / 20000.
    return torch.cat((rgb, depth.unsqueeze(-3)), dim=-3)


@dataclass
class EventCounter:
    """Observe a released->pressed->released cycle, emit once, retain confidence.

    Fixed bookkeeping is an architectural prior, not learned arithmetic. It is
    driven exclusively by the learned observer. No increment on issued actions;
    no cap at instruction K (over-pressing must remain measurable).
    """
    threshold: float = .8
    stable_samples: int = 2

    def __post_init__(self):
        if not .5 < self.threshold < 1 or self.stable_samples < 1:
            raise ValueError('Invalid event confidence/stability settings')
        self.reset()

    def reset(self):
        self.count = 0
        self.state = 'await_release'
        self.stable = 0
        self.last_sample = None

    def update(self, pressed_probability, sample_id=None):
        if sample_id is not None:
            if self.last_sample is not None and sample_id <= self.last_sample:
                raise ValueError('Each physical observation must be consumed exactly once, in order')
            self.last_sample = sample_id
        p = float(pressed_probability)
        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError('Invalid observer probability')
        confirmed = p >= self.threshold if self.state == 'released' else p <= 1 - self.threshold
        self.stable = self.stable + 1 if confirmed else 0
        event = False
        if self.stable >= self.stable_samples:
            self.stable = 0
            if self.state == 'released':
                self.state = 'pressed'
            else:
                event = self.state == 'pressed'
                self.count += int(event)
                self.state = 'released'
        return event


class SkillSelector(nn.Module):
    """Learn a discrete next skill; there is deliberately no legal-action mask."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, 3))

    def forward(self, count, goal, center_complete, cycle_active, confidence):
        c = count.float(); k = goal.float()
        x = torch.stack((c / 3, k / 3, (k - c) / 3,
                         center_complete.float(), cycle_active.float(), confidence.float()), dim=-1)
        return self.net(x)
