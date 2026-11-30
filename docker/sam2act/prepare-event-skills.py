"""Read-only dense expert decoding and grouped event/skill label audit.

Only original front/shoulder/wrist RGB-D and robot proprioception are inputs.
K, count, button displacement and task stage are annotation targets only.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import pickle
import sys
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, '/workspace/sam2act/sam2act')
from sam2act.utils.event_counting import CAMERAS
from rlbench.backend.utils import image_to_float_array


def decode_cache(m, target, size):
    if target.exists(): return
    folder=Path(m['source_path'])
    with (folder/'low_dim_obs.pkl').open('rb') as stream:demo=pickle.load(stream)
    trace=json.loads((folder/'expert_trace.json').read_text());n=len(demo)
    rgb=np.empty((n,4,3,size,size),dtype=np.uint8)
    depth=np.empty((n,4,size,size),dtype=np.uint16)
    for v,camera in enumerate(CAMERAS):
        for f in range(n):
            with Image.open(folder/f'{camera}_rgb/{f}.png') as im:
                rgb[f,v]=np.asarray(im.resize((size,size),Image.Resampling.BILINEAR)).transpose(2,0,1)
            with Image.open(folder/f'{camera}_depth/{f}.png') as im:
                d=image_to_float_array(im,2**24-1)
            near=demo[f].misc[f'{camera}_camera_near'];far=demo[f].misc[f'{camera}_camera_far']
            metric=near+(far-near)*d
            if size!=metric.shape[0]:
                metric=np.asarray(Image.fromarray(metric.astype(np.float32)).resize((size,size),Image.Resampling.NEAREST))
            depth[f,v]=np.clip(np.rint(metric*10000),0,65535).astype(np.uint16)
    counts=np.asarray([x['count'] for x in trace],dtype=np.int16)
    arrays=dict(rgb=rgb,depth_mm=depth,
        proprio=np.stack([np.r_[ob.gripper_pose,ob.gripper_open] for ob in demo]).astype(np.float32),
        state=np.asarray([int(x['button_state']=='pressed') for x in trace],dtype=np.int8),
        displacement_mm=np.asarray([x['displacement_m']*1000 for x in trace],dtype=np.float32),
        counts=counts,events=np.r_[0,np.diff(counts)].astype(np.int8))
    # Lower compression effort; atomic replacement prevents partial-cache reuse.
    temporary=target.with_suffix('.tmp')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for name,array in arrays.items():
            buf=io.BytesIO();np.save(buf,array,allow_pickle=False)
            archive.writestr(name+'.npy',buf.getvalue())
    temporary.replace(target)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--manifest', type=Path, default=Path('/workspace/docker/sam2act/long-data96-k123-20261124/manifest96.json'))
    p.add_argument('--size', type=int, default=128)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    cache = a.output / 'dense_cache'; cache.mkdir(exist_ok=True)
    manifest = json.loads(a.manifest.read_text())
    groups = defaultdict(list)
    for m in manifest:
        groups[m['required_presses'], m['target_index']].append(m['episode'])
    # Whole episodes only; no adjacent-frame leakage. Deterministic, balanced.
    rng = np.random.default_rng(11282801)
    holdout = set()
    for ids in groups.values():
        holdout.update(rng.choice(ids, 2, replace=False).tolist())
    records = []; started = time.monotonic(); sheets = []
    executor=ThreadPoolExecutor(max_workers=a.workers)
    pending={m['episode']:executor.submit(decode_cache,m,cache/f'episode{m["episode"]:03d}.npz',a.size) for m in manifest}
    for m in manifest:
        ep = m['episode']; folder = Path(m['source_path']); target = cache / f'episode{ep:03d}.npz'
        trace = json.loads((folder / 'expert_trace.json').read_text())
        with (folder / 'low_dim_obs.pkl').open('rb') as f:
            demo = pickle.load(f)
        n = len(demo); assert n == m['frames'] == len(trace)
        counts = np.asarray([x['count'] for x in trace], dtype=np.int16)
        events = np.r_[0, np.diff(counts)].astype(np.int8)
        assert set(events.tolist()) <= {0, 1} and events.sum() == m['required_presses']
        # Debounced physical state is a causal target, not a policy input.
        states = np.asarray([int(x['button_state'] == 'pressed') for x in trace], dtype=np.int8)
        mm = np.asarray([x['displacement_m'] * 1000 for x in trace], dtype=np.float32)
        pending[ep].result()
        if ep in (0,4,8,72,76,80):
            cycle = m['cycles'][-1]
            frames = [max(0,cycle['pressed_frame']-3),cycle['pressed_frame'],cycle['released_frame'],cycle['release_keyframes'][0]]
            sheet = Image.new('RGB', (4*160, 4*160+48), '#101b2c'); draw=ImageDraw.Draw(sheet)
            draw.text((8,8),f'episode{ep} K={m["required_presses"]}; original four policy cameras', fill='white')
            for col, frame in enumerate(frames):
                draw.text((col*160+4,28),f'f{frame} c{counts[frame]} '+('DOWN' if states[frame] else 'UP'),fill='white')
                for row,camera in enumerate(CAMERAS):
                    with Image.open(folder/f'{camera}_rgb/{frame}.png') as im:
                        sheet.paste(im.resize((156,132)),(col*160+2,row*160+48))
                    draw.text((col*160+4,row*160+184),camera,fill='white')
            name=f'visibility_ep{ep:03d}.png';sheet.save(a.output/name);sheets.append(name)
        records.append(dict(episode=ep,K=m['required_presses'],origin=m['target_index'],frames=n,
            split='holdout' if ep in holdout else 'fit',file=str(target),source=str(folder),
            events=int(events.sum()),pressed_frames=int(states.sum()),cycles=m['cycles'],
            keyframes=m['keyframes'],trace_sha256=hashlib.sha256((folder/'expert_trace.json').read_bytes()).hexdigest()))
        print('CACHED',ep,n,records[-1]['split'],flush=True)
    executor.shutdown(wait=True)
    result=dict(episodes=records,cameras=list(CAMERAS),image_size=a.size,
        inputs=['original four RGB-D views','measured gripper pose and opening'],
        excluded_inputs=['K','frame ordinal','elapsed time','count','task stage','button displacement','object positions','masks','overhead camera'],
        labels_only=['debounced button state','displacement mm','completed cycle events','count'],
        split_unit='entire demonstration; 6 fit + 2 heldout per K/origin combination',
        counts=dict(Counter(x['split'] for x in records)),total_frames=sum(x['frames'] for x in records),
        total_events=sum(x['events'] for x in records),visual_checks=sheets,seconds=time.monotonic()-started,
        gripper_internal_frames='collector did not record every gripper-actuation step; all saved frames retained')
    (a.output/'data_audit.json').write_text(json.dumps(result,indent=2))
    print('DENSE DATA READY',result['counts'],result['total_frames'],result['total_events'],flush=True)


if __name__ == '__main__': main()
