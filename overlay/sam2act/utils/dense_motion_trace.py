"""Optional passive post-physics tracing. Never changes policy inputs or task state."""
import json
from pathlib import Path
import numpy as np
from PIL import Image


class DenseMotionTrace:
    def __init__(self, folder, env, cameras=('front','wrist')):
        self.folder=Path(folder)/'dense_motion';self.folder.mkdir(exist_ok=False)
        self.env=env;self.scene=env._task._scene;self.cameras=tuple(cameras)
        self.task=env._task._task
        self.original_task_step=self.task.step
        self.had_instance_step='step' in self.task.__dict__
        self.old_instance_step=self.task.__dict__.get('step')
        self.checked_captures=0
        self.active=False;self.closed=False;self.decision=None;self.index=0;self.physics_steps=0
        self.stream=(self.folder/'samples.jsonl').open('w',encoding='utf-8')
        self.callback=self._after_task_step
        self.task.step=self.callback

    def begin(self, decision, action):
        if self.active:raise RuntimeError('Dense motion action overlap')
        self.decision=int(decision);self.action=np.asarray(action).tolist();self.active=True
        self._capture('before_action')

    def _after_task_step(self, *args, **kwargs):
        self.original_task_step(*args, **kwargs)
        if self.active:
            self.physics_steps+=1
            self._capture('after_physics_step')

    def _capture(self, point):
        from pyrep.backend import sim
        task=self.env._task._task;counter=task._press_counter
        row=dict(sample=self.index,t=self.decision,point=point,physics_step=self.physics_steps,
            simulation_time=float(sim.simGetSimulationTime()),
            count=int(task.press_count),stage=task.stage,button_displacement=float(task.button_displacement),
            button_state=counter.state,stable_steps=int(counter._stable_steps),
            center_reached=bool(task._center_reached),
            tip_pose=task.robot.arm.get_tip().get_pose(),
            arm_joint_positions=task.robot.arm.get_joint_positions(),
            grasped=[obj.get_name() for obj in task.robot.gripper.get_grasped_objects()],
            action=self.action,annotation_only_not_policy_input=True,images={})
        rng=np.random.get_state()
        physical_before=(row['simulation_time'],row['count'],row['button_state'],row['stable_steps'],row['button_displacement'],list(row['arm_joint_positions']))
        for camera in self.cameras:
            sensor=getattr(self.scene,'_cam_'+camera)
            # Bypass get_observation(): no observation noise or RNG consumption.
            # Explicit rendering does not advance simulation or call task.success().
            sensor.handle_explicitly();rgb=np.clip(sensor.capture_rgb()*255.,0,255).astype(np.uint8)
            path=Path(camera)/f'{self.index:06d}.png';(self.folder/camera).mkdir(exist_ok=True)
            Image.fromarray(rgb).save(self.folder/path)
            row['images'][camera]=path.as_posix()
        physical_after=(float(sim.simGetSimulationTime()),int(task.press_count),counter.state,int(counter._stable_steps),float(task.button_displacement),list(task.robot.arm.get_joint_positions()))
        after_rng=np.random.get_state()
        if physical_before!=physical_after or rng[0]!=after_rng[0] or not np.array_equal(rng[1],after_rng[1]) or rng[2:]!=after_rng[2:]:
            raise RuntimeError('Dense capture modified simulation state/time or NumPy RNG')
        self.checked_captures+=1;row['capture_state_and_numpy_rng_unchanged']=True
        self.stream.write(json.dumps(row,ensure_ascii=False,default=lambda x:np.asarray(x).tolist())+'\n')
        self.index+=1

    def end(self):
        if not self.active:raise RuntimeError('Dense transition without action')
        self._capture('after_action');self.active=False;self.stream.flush()

    def close(self):
        if self.closed:return
        if self.task.step is not self.callback:
            raise RuntimeError('Task step hook replaced during dense trace')
        if self.had_instance_step:self.task.step=self.old_instance_step
        else:del self.task.step
        self.active=False;self.stream.close();self.closed=True
        (self.folder/'capture.json').write_text(json.dumps(dict(samples=self.index,physics_steps=self.physics_steps,
            cameras=list(self.cameras),read_only=True,captures_with_identical_before_after_physics_and_rng=self.checked_captures,no_extra_physics_steps=True,no_task_success_calls=True,
            no_policy_observation_or_memory_writes=True,task_step_restored=True,scene_callback_untouched=True,
            scope='Hook original task.step after its single update, including arm Scene.step and gripper direct pyrep.step/task.step paths. Endpoint captures do not advance physics. Camera RGB only; no observation-noise calls.'),indent=2))
