"""Behavioral checks: no phantom events, no instruction-dependent counting."""
import importlib.util
from pathlib import Path
import sys
import unittest

import torch

path=Path(__file__).resolve().parents[2]/'sam2act/sam2act/utils/event_counting.py'
if not path.is_file():
    path=Path(__file__).resolve().parents[2]/'overlay/sam2act/utils/event_counting.py'
spec=importlib.util.spec_from_file_location('event_counting',path)
mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)


class Tests(unittest.TestCase):
    def test_waiting_and_partial_press_do_not_count(self):
        c=mod.EventCounter();seq=[0.]*100+[.99]+[0.]*40
        self.assertEqual(sum(c.update(p,t) for t,p in enumerate(seq)),0)
    def test_complete_cycles_only_and_no_goal_saturation(self):
        c=mod.EventCounter();seq=[0.]*2+([.99]*8+[0.]*8)*4
        self.assertEqual(sum(c.update(p,t) for t,p in enumerate(seq)),4)
        self.assertEqual(c.count,4)
    def test_held_press_is_not_a_completed_cycle(self):
        c=mod.EventCounter();seq=[0.]*4+[.99]*200
        self.assertEqual(sum(c.update(p,t) for t,p in enumerate(seq)),0)
    def test_duplicate_frame_rejected(self):
        c=mod.EventCounter();c.update(.1,3)
        with self.assertRaises(ValueError):c.update(.1,3)
    def test_initial_held_button_needs_fresh_press(self):
        c=mod.EventCounter();seq=[.99]*10+[0.]*10
        self.assertEqual(sum(c.update(p,t) for t,p in enumerate(seq)),0)
    def test_observer_is_causal(self):
        torch.manual_seed(1);torch.set_num_threads(2)
        model=mod.VisualButtonObserver(hidden=16).eval()
        x=torch.randn(1,5,4,4,32,32);p=torch.randn(1,5,8)
        with torch.no_grad():
            full=model(x,p)[0];prefix=model(x[:,:3],p[:,:3])[0]
        self.assertTrue(torch.allclose(full[:,:3],prefix,atol=1e-6))
    def test_vision_only_observer_does_not_use_robot_pose(self):
        model=mod.VisualButtonObserver(hidden=16,use_proprio=False).eval()
        x=torch.randn(1,3,4,4,32,32)
        with torch.no_grad():
            first=model(x,torch.zeros(1,3,8))[0]
            second=model(x,torch.randn(1,3,8)*100)[0]
        self.assertTrue(torch.equal(first,second))


if __name__=='__main__':unittest.main()
