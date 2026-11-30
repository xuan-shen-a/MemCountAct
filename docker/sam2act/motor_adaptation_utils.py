"""Read-only expert batches and separate free-policy / fine-action diagnostics.

The expert-centred crop diagnostic supplies the NEXT expert location only to
choose the fine branch's crop. It is an oracle diagnostic, never a policy score.
"""
import copy
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, '/workspace/sam2act/sam2act')
from sam2act.utils.dataset import create_replay_temporal, _get_action
from sam2act.utils.peract_utils import CAMERAS, VOXEL_SIZES, SCENE_BOUNDS, IMAGE_SIZE
from sam2act.libs.peract.helpers.demo_loading_utils import keypoint_discovery
from sam2act.libs.peract.helpers.utils import extract_obs
from peract_colab.rlbench.utils import get_stored_demo
from sam2act.utils import rvt_utils
from sam2act.mvt import utils as mvt_utils
from sam2act.utils import peract_utils

TASK = 'put_block_back_long'
ROOT = Path('/workspace')
PROJECT = ROOT/'sam2act/sam2act'
TIMED = ['low_dim_state','gripper_pose','rot_grip_action_indicies',
         'ignore_collisions','lang_goal_embs'] + [c+s for c in CAMERAS for s in ('_rgb','_point_cloud')]
META = ['episode_idx','keypoint_idx','initial_frame','sample_frame','next_keypoint_frame']


def manifest(split):
    name = 'long-expert-pilot-20261107' if split == 'train' else 'long-val-pilot-20261111'
    return json.loads((ROOT/'docker/sam2act'/name/'manifest.json').read_text())


def action_role(meta, target_frame):
    if any(target_frame in c['release_keyframes'] for c in meta['cycles']):
        return 'button_release'
    if any(target_frame in c['press_keyframes'] for c in meta['cycles']):
        return 'button_press'
    return 'block_motion'


def train_batches():
    replay = create_replay_temporal(8, 1, True, CAMERAS, VOXEL_SIZES, 7)
    replay.recover_from_disk(TASK, str(PROJECT/'replay_temporal_memory/replay_train'/TASK))
    batches, descriptions = {}, {}
    for ep, meta in enumerate(manifest('train')):
        indices = [int(i) for i in replay._init_frame_to_idx_per_task_per_demo[TASK][ep][0]
                   if replay.is_valid_transition(i)]
        raw = replay.sample_transition_batch(batch_size=len(indices), indices=indices)
        assert len(indices) == meta['keyframe_count']
        assert raw['initial_frame'].reshape(-1).tolist() == [0]*len(indices)
        assert raw['keypoint_idx'].reshape(-1).tolist() == list(range(len(indices)))
        batch = {key:raw[key] for key in TIMED+META}
        batch['tasks'] = raw['tasks']; batch['lang_goal'] = raw['lang_goal']
        batches[ep] = batch
        descriptions[meta['required_presses']] = (str(raw['lang_goal'].reshape(-1)[0]), raw['lang_goal_embs'][0,0].copy())
    return batches, descriptions


def val_batches(descriptions):
    """Decode the independent val data without creating another augmented replay."""
    batches = {}
    for ep, meta in enumerate(manifest('val')):
        print(f'Loading independent validation episode {ep}/11',flush=True)
        folder = PROJECT/'data_memory/val'/TASK/'all_variations/episodes'
        demo = get_stored_demo(data_path=str(folder), index=ep)
        keys = [int(k) for k in keypoint_discovery(demo)]
        assert keys == meta['keyframes']
        description = pickle.loads((folder/f'episode{ep}/variation_descriptions.pkl').read_bytes())[0]
        expected, embedding = descriptions[meta['required_presses']]
        assert description == expected, (description,expected)
        rows = []
        for k, target in enumerate(keys):
            sample = 0 if k == 0 else keys[k-1]
            _, rotgrip, collision, _, _ = _get_action(demo[target], demo[max(0,target-1)],
                SCENE_BOUNDS, VOXEL_SIZES, 5, False)
            row = extract_obs(copy.deepcopy(demo[sample]), CAMERAS, t=k, episode_length=25)
            row.update(gripper_pose=demo[target].gripper_pose.copy(),
                       rot_grip_action_indicies=np.asarray(rotgrip,dtype=np.int32),
                       ignore_collisions=np.asarray([collision],dtype=np.int32),
                       lang_goal_embs=embedding.copy(),episode_idx=ep,keypoint_idx=k,
                       initial_frame=0,sample_frame=sample,next_keypoint_frame=target)
            rows.append(row)
        batch = {key: np.stack([r[key] for r in rows])[:,None] for key in TIMED}
        # Match the replay schema: raw RLBench poses can be float64, while
        # the CUDA renderer and camera matrices require float32.
        batch = {key:value.astype(np.float32) if value.dtype.kind=='f' else value
                 for key,value in batch.items()}
        batch.update({key:np.asarray([r[key] for r in rows],dtype=np.int64) for key in META})
        batch['tasks'] = [TASK]*len(keys)
        batch['lang_goal'] = np.asarray([[description]]*len(keys),dtype=object)
        assert np.allclose(batch['low_dim_state'][:,0,-1],1-np.arange(len(keys))/12)
        batches[ep] = batch
        del demo
    return batches


def tensor_batch(batches, selections, device='cuda:0'):
    raw = {key:np.stack([batches[ep][key][k] for ep,k in selections]) for key in TIMED+META}
    raw['tasks'] = [TASK]*len(selections)
    raw['lang_goal'] = np.asarray([batches[ep]['lang_goal'][k] for ep,k in selections],dtype=object)
    batch = {key:torch.as_tensor(value,device=device) for key,value in raw.items()
             if isinstance(value,np.ndarray) and value.dtype.kind not in ('O','U','S')}
    batch['tasks'] = raw['tasks']; batch['lang_goal'] = raw['lang_goal']
    return raw, batch


@torch.no_grad()
def predict_batch(agent, batch, expert_crop=False):
    net = agent._network
    assert not net.training and not net.use_memory
    obs, pcd = peract_utils._preprocess_inputs(batch, agent.cameras)
    pc, features = rvt_utils.get_pc_img_feat(obs,pcd)
    pc, features = rvt_utils.move_pc_in_bound(pc,features,agent.scene_bounds,no_op=not agent.move_pc_in_bound)
    centres, inverse, normalised = [], [], []
    for cloud, target in zip(pc,batch['gripper_pose'][:,0,:3]):
        local, undo = mvt_utils.place_pc_in_cube(cloud,target,
            with_mean_or_bounds=agent._place_with_mean,scene_bounds=None if agent._place_with_mean else agent.scene_bounds)
        centres.append(local);inverse.append(undo)
        normalised.append(mvt_utils.place_pc_in_cube(cloud,
            with_mean_or_bounds=agent._place_with_mean,scene_bounds=None if agent._place_with_mean else agent.scene_bounds)[0])
    target_local = torch.stack(centres)
    original = net.get_wpt
    if expert_crop:
        def diagnostic_crop(out,mvt1_or_mvt2,dyn_cam_info,y_q=None):
            return target_local if mvt1_or_mvt2 else original(out,mvt1_or_mvt2,dyn_cam_info,y_q)
        net.get_wpt = diagnostic_crop
    try:
        with torch.autocast('cuda',enabled=agent.amp):
            output = net(pc=normalised,img_feat=features,proprio=batch['low_dim_state'][:,0].float(),
                         lang_emb=batch['lang_goal_embs'][:,0].float(),img_aug=0)
            _, rotation,grip,collision,y_q,_ = agent.get_q(output,
                dims=(len(normalised),net.num_img,net.img_size,net.img_size))
            points,quats,grips,collisions = agent.get_pred(output,rotation,grip,collision,y_q,inverse,None)
        return (points.float().cpu().numpy(),np.asarray(quats),grips.cpu().numpy().reshape(-1),collisions.cpu().numpy().reshape(-1))
    finally:
        net.get_wpt = original


def aggregates(rows):
    def stats(rs):
        error=np.asarray([r['position_error_mm'] for r in rs])
        return {'n':len(rs),'mean_position_mm':float(error.mean()),'median_position_mm':float(np.median(error)),
                'p90_position_mm':float(np.percentile(error,90)),
                'within_5mm':float((error<=5).mean()),'within_10mm':float((error<=10).mean()),
                'gripper_accuracy':float(np.mean([r['gripper_correct'] for r in rs])),
                'rotation_within_10deg':float(np.mean([r['rotation_error_deg']<=10 for r in rs])),
                'collision_accuracy':float(np.mean([r['collision_correct'] for r in rs]))}
    return {'all':stats(rows), **{role:stats([r for r in rows if r['role']==role])
                                 for role in sorted(set(r['role'] for r in rows))}}


def evaluate_motor(agent,batches,batch_size=4):
    agent.eval()
    meta = manifest('val')
    selections=[(ep,k) for ep,b in batches.items() for k in range(len(b['sample_frame']))]
    result = {}
    for mode in ('free_policy','expert_crop_diagnostic'):
        rows=[]
        for start in range(0,len(selections),batch_size):
            selected=selections[start:start+batch_size]
            raw,batch=tensor_batch(batches,selected)
            points,quats,grips,collisions=predict_batch(agent,batch,mode=='expert_crop_diagnostic')
            for i,(ep,k) in enumerate(selected):
                truth=raw['gripper_pose'][i,0]
                dot=np.clip(abs(np.dot(quats[i]/np.linalg.norm(quats[i]),truth[3:]/np.linalg.norm(truth[3:]))),0,1)
                rows.append({'episode':ep,'k':k,'K':meta[ep]['required_presses'],
                    'role':action_role(meta[ep],int(raw['next_keypoint_frame'][i])),
                    'position_error_mm':float(np.linalg.norm(points[i]-truth[:3])*1000),
                    'rotation_error_deg':float(np.degrees(2*np.arccos(dot))),
                    'gripper_correct':bool(grips[i]==raw['rot_grip_action_indicies'][i,0,-1]),
                    'collision_correct':bool(collisions[i]==raw['ignore_collisions'][i,0,0])})
        result[mode]={'metrics':aggregates(rows),'samples':rows}
    result['protocol']='Expert observations, no optimizer updates. expert_crop_diagnostic supplies oracle next location to the fine crop; neither mode is a closed-loop task success rate.'
    return result
