"""Frozen event controller with checked seeded resets and declared timing tests.

Only measurement/reset/physical timing instrumentation is added. The imported
controller, neural weights, count thresholds and task success remain unchanged.
"""
import argparse
import json
import pickle
from pathlib import Path
import runpy
import sys
import numpy as np
from rlbench.task_environment import TaskEnvironment
from rlbench.backend.scene import Scene
from pyrep.robots.configuration_paths.arm_configuration_path import ArmConfigurationPath

p=argparse.ArgumentParser(add_help=False)
p.add_argument('--fixture-root',type=Path,required=True)
p.add_argument('--timing',choices=['normal','pause','slow'],default='normal')
a,rest=p.parse_known_args()
output=Path(rest[rest.index('--event-output')+1]);output.parent.mkdir(parents=True,exist_ok=True)
fixture_audit=[];timing_audit=[]
old_get=TaskEnvironment.get_demos
def get_demos(self,amount,live_demos=False,**kwargs):
    if live_demos:return old_get(self,amount,live_demos=live_demos,**kwargs)
    assert amount==1 and not kwargs.get('random_selection',True)
    i=kwargs['from_episode_number']
    record=pickle.loads((a.fixture_root/f'episode{i:04d}.pkl').read_bytes())
    self._event_reset_fixture=record
    return [record['demo']]
TaskEnvironment.get_demos=get_demos
old_reset=TaskEnvironment.reset_to_demo
def checked_reset(self,demo):
    result=old_reset(self,demo);record=self._event_reset_fixture
    initial=record['audit']['initial_scoring_only']
    measured=dict(block=self._task._block.get_pose(),button=self._task._button.get_pose(),joints=self._task.robot.arm.get_joint_positions())
    errors={k:float(np.max(np.abs(np.asarray(initial[k])-measured[k]))) for k in initial}
    error=max(errors.values())
    if errors['block']>1e-4 or errors['button']>1e-4 or errors['joints']>1e-3:raise RuntimeError(f'Paired initial pose mismatch: {errors}')
    fixture_audit.append(dict(episode=record['audit']['episode'],K=record['audit']['K'],max_abs_error=error,component_errors=errors))
    (output.parent/'reset_verification.json').write_text(json.dumps(fixture_audit,indent=2))
    return result
TaskEnvironment.reset_to_demo=checked_reset


def active_capture(scene):
    cap=getattr(getattr(scene.task,'step',None),'__self__',None)
    return cap if cap is not None and hasattr(cap,'actions_issued') and not cap.closed else None


old_scene_step=Scene.step
def pause_step(self):
    old_scene_step(self)
    cap=active_capture(self)
    if cap is None or a.timing!='pause':return
    done=getattr(cap,'_timing_paused',set())
    # Fixed decision indices, never contact state/count/ground truth triggers.
    if cap.decision not in (4,7,10) or cap.decision in done:return
    done.add(cap.decision);cap._timing_paused=done
    targets=self.robot.arm.get_joint_target_positions()
    self.robot.arm.set_joint_target_positions(self.robot.arm.get_joint_positions())
    start=cap.decision
    try:
        for _ in range(20):old_scene_step(self)
    finally:self.robot.arm.set_joint_target_positions(targets)
    timing_audit.append(dict(episode=cap.episode,decision=start,extra_physics_steps=20,kind='hold_current_joints',uses_ground_truth=False))
    (output.parent/'timing_interventions.json').write_text(json.dumps(timing_audit,indent=2))
Scene.step=pause_step

old_path_step=ArmConfigurationPath.step
def slow_step(self):
    # Advance planned targets every second physical step. Still run Scene.step
    # on every iteration: this is a real timing perturbation, not copied images.
    if a.timing=='slow':
        self._timing_calls=getattr(self,'_timing_calls',0)+1
        if self._timing_calls%2==0:return False
    return old_path_step(self)
if a.timing=='slow':ArmConfigurationPath.step=slow_step

sys.argv=['/workspace/docker/sam2act/eval-event-skills.py',*rest]
try:runpy.run_path(sys.argv[0],run_name='__main__')
finally:
    (output.parent/'timing_protocol.json').write_text(json.dumps(dict(condition=a.timing,
        pause_decisions=[4,7,10] if a.timing=='pause' else [],pause_steps=20,
        path_target_advance_every=2 if a.timing=='slow' else 1,
        physical_observer_runs_on_every_task_step=True,policy_and_success_unchanged=True),indent=2))
