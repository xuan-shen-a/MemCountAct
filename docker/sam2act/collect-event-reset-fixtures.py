"""Create lightweight test reset fixtures, never imitation-learning data.

RLBench Demo.restore_state only restores NumPy state, then reset_to_demo calls
the normal reset. We save that same state and variation, plus an independent
pose check. No action trajectory, reward or hidden state is fed to the policy.
"""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
from PIL import Image
from rlbench import Environment
from rlbench.demo import Demo
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.tasks.put_block_back_long import PutBlockBackLong
from sam2act.libs.peract.helpers.utils import create_obs_config


def measured(task):
    return {k:np.asarray(v).tolist() for k,v in dict(block=task._block.get_pose(), button=task._button.get_pose(),
                joints=task.robot.arm.get_joint_positions()).items()}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();plan=json.loads((a.root/'protocol.json').read_text())
    folder=a.root/'fixtures';folder.mkdir(exist_ok=True)
    config=create_obs_config(['front','left_shoulder','right_shoulder','wrist'],[128,128],method_name='',use_mask_from_replay=False)
    env=Environment(MoveArmThenGripper(EndEffectorPoseViaPlanning(),Discrete()),obs_config=config,headless=True)
    env.launch();rows=[]
    try:
        te=env.get_task(PutBlockBackLong)
        for row in plan['resets']:
            out=folder/f'episode{row["episode"]:04d}.pkl'
            if out.exists():
                saved=pickle.loads(out.read_bytes());rows.append(saved['audit']);continue
            np.random.seed(row['seed']);state=np.random.get_state()
            te.set_variation(row['variation']);desc,obs=te.reset();initial=measured(te._task)
            demo=Demo([],random_seed=state);demo.variation_number=row['variation']
            # Exact same API used by normal stored-demo evaluation, replay twice.
            errors=[];component_errors=[]
            for _ in range(2):
                te.reset_to_demo(demo);again=measured(te._task)
                components={k:float(np.max(np.abs(np.asarray(initial[k])-again[k]))) for k in initial}
                errors.append(max(components.values()));component_errors.append(components)
            print('RESET_ERROR',row['episode'],component_errors,flush=True)
            # Native physics settling is not bit-identical across reset calls.
            # Position/quaternion checks and joint-angle checks have separate units.
            if any(e['block']>1e-4 or e['button']>1e-4 or e['joints']>1e-3 for e in component_errors):
                raise RuntimeError(f'Reset not reproducible within declared tolerances: {row}, {component_errors}')
            audit={**row,'replay_max_abs_error':max(errors),'replay_component_errors':component_errors,'description':desc[0], 'initial_scoring_only':initial}
            out.write_bytes(pickle.dumps(dict(demo=demo,audit=audit),protocol=4))
            if row['episode']<12:Image.fromarray(obs.front_rgb).save(folder/f'episode{row["episode"]:04d}.png')
            rows.append(audit);print('FIXTURE',row['episode'],row['K'],flush=True)
            (a.root/'fixture_progress.json').write_text(json.dumps(rows,indent=2))
    finally:env.shutdown()
    (a.root/'fixtures_complete.json').write_text(json.dumps(dict(episodes=len(rows),all_replayed_twice=True,max_abs_error=max(r['replay_max_abs_error'] for r in rows)),indent=2))


if __name__=='__main__':main()
