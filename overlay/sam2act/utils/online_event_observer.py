"""Causal learned observer API, accepting only measured images and robot pose."""
from pathlib import Path

import numpy as np
import torch

from sam2act.utils.event_counting import VisualButtonObserver,EventCounter,encode_rgbd


class OnlineEventObserver:
    def __init__(self, checkpoint, device='cuda:0'):
        self.device=device
        weights=torch.load(Path(checkpoint),map_location=device,weights_only=False)
        self.model=VisualButtonObserver(use_proprio=weights['protocol']['use_proprio']).to(device).eval()
        self.model.load_state_dict(weights['model'],strict=True)
        self.counter=EventCounter(threshold=weights['threshold'],stable_samples=2)
        self.reset()

    def reset(self):
        self.hidden=None;self.counter.reset();self.samples=0;self.pressed_probability=0.
        self.last_event=False

    @torch.no_grad()
    def observe(self, rgb, depth_mm, measured_gripper_pose_and_opening=None):
        # No **kwargs: task metadata cannot accidentally enter this API.
        x=encode_rgbd(np.asarray(rgb)[None,None],np.asarray(depth_mm)[None,None]).to(self.device)
        proprio=None
        if self.model.use_proprio:
            if np.asarray(measured_gripper_pose_and_opening).shape!=(8,):
                raise ValueError('Proprioceptive observer requires exactly eight measured robot values')
            proprio=torch.as_tensor(np.asarray(measured_gripper_pose_and_opening)[None,None],device=self.device,dtype=torch.float32)
        logits,_,self.hidden=self.model(x,proprio,self.hidden)
        self.pressed_probability=float(logits.float().softmax(-1)[0,0,1])
        self.last_event=self.counter.update(self.pressed_probability,self.samples)
        self.samples+=1
        return dict(sample=self.samples-1,p_pressed=self.pressed_probability,
            estimated_count=self.counter.count,event=self.last_event,event_state=self.counter.state)
