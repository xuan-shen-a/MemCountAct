"""Official evaluator with a measured, high-frequency event observation stream.

Source control: identical extra camera/observer calls, actions untouched.
Learned pilot: explicit coarse/fine skill routing, learned high-level selection.
Rule pilot: same perception/actions, disclosed programmatic c<K skill choice.
Simulator count/state are logged ONLY AFTER observer predictions for scoring.
"""
import argparse
import json
import os
from pathlib import Path
import random
import runpy
import sys

os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
sys.path.insert(0,'/workspace/sam2act/sam2act')
import cv2
import numpy as np
import torch
from PIL import Image
from sam2act.utils.online_event_observer import OnlineEventObserver
from sam2act.utils.event_counting import CAMERAS,SkillSelector
from sam2act.utils.custom_rlbench_env import CustomMultiTaskRLBenchEnv2
from sam2act.models.sam2act_agent import SAM2Act_Agent

p=argparse.ArgumentParser(add_help=False)
p.add_argument('--event-root',type=Path,required=True)
p.add_argument('--event-output',type=Path,required=True)
p.add_argument('--controller',choices=['source','learned','rule'],default='learned')
p.add_argument('--observer-name',default='observer')
p.add_argument('--event-seed',type=int,default=2111012)
p.add_argument('--save-event-inputs',action='store_true',help='Training-reset diagnostic collection only; never fit validation/test captures')
a,rest=p.parse_known_args();a.event_output.mkdir(parents=True,exist_ok=False)
random.seed(a.event_seed);np.random.seed(a.event_seed);torch.manual_seed(a.event_seed);torch.cuda.manual_seed_all(a.event_seed);torch.set_num_threads(4)
observer=OnlineEventObserver(a.event_root/a.observer_name/'model.pt')
selector=SkillSelector().cuda().eval()
selector.load_state_dict(torch.load(a.event_root/'skill_selector.pt',map_location='cuda:0',weights_only=False)['model'])
active=[None]


class Capture:
    def __init__(self,env,episode):
        self.env=env;self.task=env._task._task;self.scene=env._task._scene
        self.robot=self.task.robot;self.episode=episode
        self.folder=a.event_output/f'episode{episode:04d}';self.folder.mkdir(exist_ok=False)
        self.saved_rgb=[];self.saved_depth=[];self.saved_proprio=[]
        self.fp=(self.folder/'events.jsonl').open('w');self.center_latched=False
        self.original=self.task.step;self.had_instance='step' in self.task.__dict__
        self.old_instance=self.task.__dict__.get('step');self.callback=self.after_step
        self.task.step=self.callback;self.closed=False;self.decision=0;self.skill=-1 if a.controller=='source' else 0;self.actions_issued=0
        self.goal=None;self.last_selection=None
        self.button_entered=False;self.button_approached=False
        observer.reset()
        self.video=cv2.VideoWriter(str(self.folder/'motion.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20.,(512,282))
        if not self.video.isOpened():raise RuntimeError('Cannot open review video writer')
        self.capture()

    def after_step(self,*args,**kwargs):
        self.original(*args,**kwargs)
        self.capture()

    def capture(self):
        from pyrep.backend import sim
        before_time=float(sim.simGetSimulationTime());before_rng=np.random.get_state()
        rgb=[];depth=[]
        for camera in CAMERAS:
            attr={'left_shoulder':'_cam_over_shoulder_left','right_shoulder':'_cam_over_shoulder_right'}.get(camera,'_cam_'+camera)
            sensor=getattr(self.scene,attr)
            sensor.handle_explicitly()
            rgb.append(np.clip(sensor.capture_rgb()*255.,0,255).astype(np.uint8).transpose(2,0,1))
            d=sensor.capture_depth(in_meters=True)
            depth.append(np.clip(np.rint(d*10000),0,65535).astype(np.uint16))
        pose=np.r_[self.robot.arm.get_tip().get_pose(),float(np.mean(self.robot.gripper.get_open_amount())>.9)]
        row=observer.observe(np.stack(rgb),np.stack(depth),pose)
        row.update(decision=self.decision,action_skill=self.skill,goal_from_language=self.goal)
        # Scoring only, deliberately separated from observe() and dispatcher().
        row['scoring_only']=dict(count=int(self.task.press_count),stage=self.task.stage,
            pressed=self.task._press_counter.state=='pressed',displacement=float(self.task.button_displacement),
            never_policy_input=True)
        after_rng=np.random.get_state()
        if before_time!=float(sim.simGetSimulationTime()) or before_rng[0]!=after_rng[0] or not np.array_equal(before_rng[1],after_rng[1]) or before_rng[2:]!=after_rng[2:]:
            raise RuntimeError('Event observation changed simulation time or NumPy RNG')
        row['no_extra_physics_or_numpy_rng_change']=True
        if a.save_event_inputs:
            self.saved_rgb.append(np.stack(rgb));self.saved_depth.append(np.stack(depth));self.saved_proprio.append(pose)
        self.fp.write(json.dumps(row)+'\n')
        frame=np.zeros((282,512,3),np.uint8)
        for i,v in enumerate([0,3]):frame[26:,i*256:(i+1)*256]=cv2.resize(rgb[v].transpose(1,2,0),(256,256))[:,:,::-1]
        text=f't={self.decision} count predicted/actual={observer.counter.count}/{row["scoring_only"]["count"]} goal={self.goal}'
        cv2.putText(frame,text,(6,11),cv2.FONT_HERSHEY_SIMPLEX,.40,(240,240,240),1,cv2.LINE_AA)
        cv2.putText(frame,f'pDown={observer.pressed_probability:.2f} {observer.counter.state} skill={self.skill}',(6,23),cv2.FONT_HERSHEY_SIMPLEX,.38,(150,240,190),1,cv2.LINE_AA)
        self.video.write(frame)

    @torch.no_grad()
    def dispatch(self,state,goals,proprio):
        # Only the model's current phase prediction can latch center completion.
        # No simulator stage or object position is consulted here.
        # Physical task stage can change as soon as the held block touches the
        # center. Complete the learned MOVE skill's release before approaching
        # the button; use the original low_dim_state gripper bit, not grasp GT.
        gripper_open=bool(proprio[0,0]>.5)
        self.center_latched |= bool(state['aux_phase_logits'].argmax(-1)[0]!=0) and gripper_open
        goal=int(goals[0]);count=observer.counter.count;self.goal=goal
        # A completed UP command is either initial approach or release. The
        # arm action mode reports completion before the next policy call.
        if self.button_entered and self.skill==2:self.button_approached=True
        should_release=observer.counter.state=='pressed' or observer.pressed_probability>=observer.counter.threshold
        if should_release:
            # Internal press-once skill must release before selecting a next skill.
            skill=2;high=1
        else:
            if a.controller=='rule':
                high=0 if not self.center_latched else 1 if count<goal else 2
            else:
                pred=selector(torch.tensor([count],device='cuda'),goals,
                    torch.tensor([self.center_latched],device='cuda'),torch.tensor([False],device='cuda'),
                    torch.tensor([max(observer.pressed_probability,1-observer.pressed_probability)],device='cuda'))
                high=int(pred.argmax(-1)[0])
            if high==1:
                if not self.button_entered:self.button_entered=True
                skill=1 if self.button_approached else 2
            else:skill=0 if high==0 else 3
        self.skill=skill
        rule_high=0 if not self.center_latched else 1 if count<goal else 2
        self.last_selection=dict(count=count,goal=goal,center_from_prediction=self.center_latched,
            high_level_choice=high,action_skill=skill,rule_choice=rule_high,
            rule_agrees=high==rule_high if not should_release else None,
            release_is_internal_ordered_skill=should_release,
            approach_completed=self.button_approached,button_phase_dispatch='up approach, learned down until visual press, learned up release; event count only after full cycle')
        return torch.tensor([skill],device=goals.device)

    def close(self):
        if self.closed:return
        if self.task.step is not self.callback:raise RuntimeError('Event capture hook was overwritten')
        if self.had_instance:self.task.step=self.old_instance
        else:del self.task.step
        self.fp.close();self.video.release();self.closed=True
        if a.save_event_inputs:
            np.savez_compressed(self.folder/'measured_inputs.npz',rgb=np.stack(self.saved_rgb),
                depth_mm=np.stack(self.saved_depth),proprio=np.asarray(self.saved_proprio,dtype=np.float32))


original_reset=CustomMultiTaskRLBenchEnv2.reset_to_demo
def reset(self,i,variation_number=-1):
    if active[0] is not None:active[0].close()
    obs=original_reset(self,i,variation_number);active[0]=Capture(self,i)
    return obs
CustomMultiTaskRLBenchEnv2.reset_to_demo=reset
original_act=SAM2Act_Agent.act
def act(self,*args,**kwargs):
    capture=active[0]
    if capture is None:raise RuntimeError('Event observer must start at reset')
    capture.decision=capture.actions_issued
    net=self._net_mod
    if a.controller!='source':
        if not net.skill_action_decoding:raise ValueError('Learned/rule controller requires trained skill decoders')
        net.mvt1.skill_dispatcher=capture.dispatch
    elif net.skill_action_decoding:
        raise ValueError('Source control must use original source checkpoint')
    result=original_act(self,*args,**kwargs)
    capture.goal=self._last_action_debug.get('goal_presses_from_language',capture.goal)
    self._last_action_debug['event_observer']=dict(estimated_count=observer.counter.count,
        p_pressed=observer.pressed_probability,event_state=observer.counter.state,
        physical_samples=observer.samples,controller=a.controller,
        event_input='original four RGB-D'+(' + measured robot tip pose/opening' if observer.model.use_proprio else ' only')+'; no simulator state',
        selection=capture.last_selection)
    capture.actions_issued+=1
    return result
SAM2Act_Agent.act=act

# Keep the previous decision-time alignment; observer has no time input at all.
from sam2act.utils.decision_time import with_decision_time
original_step=CustomMultiTaskRLBenchEnv2.step
def aligned_step(self,action):
    transition=original_step(self,action)
    if self._time_in_state:
        transition.observation=with_decision_time(transition.observation,self._i,self._episode_length)
        self._previous_obs_dict=transition.observation
    return transition
CustomMultiTaskRLBenchEnv2.step=aligned_step
sys.argv=[str(Path('/workspace/sam2act/sam2act/eval.py')),*rest]
try:runpy.run_path(sys.argv[0],run_name='__main__')
finally:
    if active[0] is not None:active[0].close()
