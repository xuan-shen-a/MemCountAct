"""Synthetic observation-stream checks; these are NOT physical robot trials."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,'/workspace/sam2act/sam2act')
from sam2act.utils.event_counting import VisualButtonObserver,EventCounter


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--observer-name',default='observer');a=p.parse_args()
    torch.set_num_threads(4)
    weights=torch.load(a.root/a.observer_name/'model.pt',map_location='cuda',weights_only=False)
    model=VisualButtonObserver(use_proprio=weights['protocol']['use_proprio']).cuda().eval();model.load_state_dict(weights['model'])
    spec=importlib.util.spec_from_file_location('fit_observer',Path(__file__).with_name('train-event-observer.py'));fit=importlib.util.module_from_spec(spec);spec.loader.exec_module(fit)
    meta=json.loads((a.root/'data_audit.json').read_text());rows=[]
    for ep in (2,4,9):
        entry=meta['episodes'][ep]
        with np.load(entry['file']) as z:data={k:z[k] for k in z.files}
        first=entry['cycles'][0];last=entry['cycles'][-1]
        for case,frame in [('hold_before_press',first['pressed_frame']-12),('hold_button_down',first['pressed_frame']+1),('hold_after_release',last['released_frame']+8)]:
            indices=np.r_[np.arange(frame+1),np.repeat(frame,80),np.arange(frame+1,len(data['state']))]
            augmented={k:v[indices] for k,v in data.items()}
            probs=fit.sequence_predictions(model,augmented,'cuda:0')
            counter=EventCounter(threshold=weights['threshold'],stable_samples=2)
            for t,p in enumerate(probs):counter.update(p,t)
            rows.append(dict(episode=ep,case=case,repeated_observation=frame,extra_observations=80,
                expected_count=entry['K'],predicted_count=counter.count,correct=counter.count==entry['K']))
    result=dict(observer=a.observer_name,scope='Offline repeated RGB-D/proprio observations only; no physical intervention and no task-success claim',
        all_counts_unchanged=all(r['correct'] for r in rows),cases=len(rows),rows=rows)
    (a.root/a.observer_name/'pause_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
