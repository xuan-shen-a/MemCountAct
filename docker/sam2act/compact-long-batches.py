"""Exact PerAct PNG decoding, only at full-episode input keyframes.

No new suffix replay is written. Language embeddings are reused from the
unchanged official-schema replay; physical trace metadata supplies labels only.
"""
import copy
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, '/workspace/sam2act/sam2act')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pyrep.objects import VisionSensor
from rlbench.backend.utils import image_to_float_array
from sam2act.utils.dataset import create_replay_temporal, _get_action
from sam2act.utils.peract_utils import CAMERAS, VOXEL_SIZES, SCENE_BOUNDS
from sam2act.libs.peract.helpers.demo_loading_utils import keypoint_discovery
from sam2act.libs.peract.helpers.utils import extract_obs

# Batch schema used by the action trainer. Keeping the two definitions here
# avoids importing the old, otherwise unused motor-diagnostic utility module.
TIMED = ['low_dim_state','gripper_pose','rot_grip_action_indicies',
         'ignore_collisions','lang_goal_embs'] + [c+s for c in CAMERAS for s in ('_rgb','_point_cloud')]
META = ['episode_idx','keypoint_idx','initial_frame','sample_frame','next_keypoint_frame']

TASK = 'put_block_back_long'
PROJECT = Path('/workspace/sam2act/sam2act')


def language_cache():
    # Publication-only portability path: exported from the original replay.
    # No change to the cached language or embedding values.
    portable = Path('/workspace/docker/sam2act/long-event-skills-20261128/language_cache.npz')
    if portable.is_file():
        with np.load(portable, allow_pickle=False) as data:
            return {k: (str(data[f'language_{k}'].item()), data[f'embedding_{k}'].copy())
                    for k in (1, 2, 3)}
    replay = create_replay_temporal(8, 1, True, CAMERAS, VOXEL_SIZES, 7)
    replay.recover_from_disk(TASK, str(PROJECT/'replay_temporal_memory/replay_train'/TASK))
    old = json.loads(Path('/workspace/docker/sam2act/long-expert-pilot-20261107/manifest.json').read_text())
    result = {}
    for ep in (0, 4, 8):
        idx = int(replay._init_frame_to_idx_per_task_per_demo[TASK][ep][0][0])
        raw = replay.sample_transition_batch(batch_size=1, indices=[idx])
        result[old[ep]['required_presses']] = (str(raw['lang_goal'].reshape(-1)[0]), raw['lang_goal_embs'][0, 0].copy())
    return result


def load_episode(data_root, meta, descriptions):
    ep = meta['episode']
    folder = Path(data_root)/TASK/'all_variations/episodes'/f'episode{ep}'
    with (folder/'low_dim_obs.pkl').open('rb') as f:
        demo = pickle.load(f)
    keys = [int(k) for k in keypoint_discovery(demo)]
    assert keys == meta['keyframes'], (ep, keys, meta['keyframes'])
    description = pickle.loads((folder/'variation_descriptions.pkl').read_bytes())[0]
    expected, embedding = descriptions[meta['required_presses']]
    assert description == expected
    rows = []
    for k, target in enumerate(keys):
        sample = 0 if k == 0 else keys[k-1]
        obs = copy.deepcopy(demo[sample])
        for camera in CAMERAS:
            with Image.open(folder/f'{camera}_rgb/{sample}.png') as im:
                setattr(obs, camera+'_rgb', np.array(im))
            with Image.open(folder/f'{camera}_depth/{sample}.png') as im:
                depth = image_to_float_array(im, 2**24-1)
            near, far = (obs.misc[f'{camera}_camera_{x}'] for x in ('near', 'far'))
            depth = near + depth*(far-near)
            setattr(obs, camera+'_depth', depth)
            setattr(obs, camera+'_point_cloud', VisionSensor.pointcloud_from_depth_and_camera_params(
                depth, obs.misc[f'{camera}_camera_extrinsics'], obs.misc[f'{camera}_camera_intrinsics']))
        _, rotgrip, collision, _, _ = _get_action(demo[target], demo[max(0,target-1)], SCENE_BOUNDS, VOXEL_SIZES, 5, False)
        row = extract_obs(obs, CAMERAS, t=k, episode_length=25)
        row.update(gripper_pose=demo[target].gripper_pose.copy(),
                   rot_grip_action_indicies=np.asarray(rotgrip,dtype=np.int32),
                   # Replay stores the input observation's collision flag via
                   # extract_obs, rather than the next target's flag.
                   ignore_collisions=np.asarray([demo[sample].ignore_collisions],dtype=np.int32),
                   lang_goal_embs=embedding.copy(), episode_idx=ep, keypoint_idx=k,
                   initial_frame=0, sample_frame=sample, next_keypoint_frame=target)
        rows.append(row)
    batch = {key:np.stack([r[key] for r in rows])[:,None] for key in TIMED}
    batch = {key:v.astype(np.float32) if v.dtype.kind=='f' else v for key,v in batch.items()}
    batch.update({key:np.asarray([r[key] for r in rows],dtype=np.int64) for key in META})
    batch.update(tasks=[TASK]*len(keys),lang_goal=np.asarray([[description]]*len(keys),dtype=object))
    return batch


def verify(output):
    """Compare all fields consumed by training for all 24 old demos."""
    manifest = json.loads(Path('/workspace/docker/sam2act/long-expert-pilot-20261107/manifest.json').read_text())
    descriptions = language_cache()
    replay = create_replay_temporal(8,1,True,CAMERAS,VOXEL_SIZES,7)
    replay.recover_from_disk(TASK,str(PROJECT/'replay_temporal_memory/replay_train'/TASK))
    records = []
    for meta in manifest:
        ep = meta['episode']
        batch = load_episode(PROJECT/'data_memory/train', meta, descriptions)
        indices = [int(i) for i in replay._init_frame_to_idx_per_task_per_demo[TASK][ep][0] if replay.is_valid_transition(i)]
        reference = replay.sample_transition_batch(batch_size=len(indices),indices=indices)
        errors = {}
        for key in TIMED+META:
            assert batch[key].shape == reference[key].shape, (ep,key,batch[key].shape,reference[key].shape)
            if batch[key].dtype.kind=='f':
                delta=float(np.max(np.abs(batch[key]-reference[key])))
                assert np.allclose(batch[key],reference[key],rtol=1e-6,atol=1e-7),(ep,key,delta)
                errors[key]=delta
            else:
                assert np.array_equal(batch[key],reference[key]),(ep,key)
        assert np.array_equal(batch['lang_goal'].reshape(-1),reference['lang_goal'].reshape(-1)), (batch['lang_goal'].shape, reference['lang_goal'].shape)
        records.append({'episode':ep,'length':len(indices),'max_absolute_errors':errors})
        print('EQUIVALENT',ep,flush=True)
    Path(output).write_text(json.dumps({'passed':True,'episodes':records,'fields':TIMED+META,
        'protocol':'All old24 full-episode consumed fields; exact integers/RGB/language, float rtol1e-6 atol1e-7'},indent=2))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--verify-output',required=True)
    verify(p.parse_args().verify_output)
