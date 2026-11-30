"""Train a causal observer; select on training-reset calibration episodes only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, '/workspace/sam2act/sam2act')
from sam2act.utils.event_counting import VisualButtonObserver, EventCounter, encode_rgbd


def sequence_predictions(model, data, device):
    state = None; results = []
    with torch.no_grad():
        for start in range(0, len(data['state']), 32):
            x = encode_rgbd(data['rgb'][None,start:start+32], data['depth_mm'][None,start:start+32]).to(device)
            proprio = torch.tensor(data['proprio'][None,start:start+32], device=device)
            logits, _, state = model(x, proprio, state)
            results.extend(logits[0].float().softmax(-1)[:,1].cpu().tolist())
    return np.asarray(results)


def score_probabilities(probabilities, datasets, ids, threshold=.8):
    rows = []; true_positive = predicted_positive = actual_positive = 0
    state_correct = frames = 0
    for ep in ids:
        data = datasets[ep]; probs = probabilities[ep]
        counter = EventCounter(threshold=threshold, stable_samples=2)
        emitted = [t for t, p in enumerate(probs) if counter.update(p, t)]
        truth = np.flatnonzero(data['events']).tolist()
        # Sequential one-to-one boundary matching; timing tolerance is explicit.
        unmatched = set(truth); matched = []
        for t in emitted:
            near = [u for u in unmatched if abs(t-u) <= 6]
            if near:
                u = min(near, key=lambda u:abs(t-u));unmatched.remove(u);matched.append((u,t))
        true_positive += len(matched);predicted_positive += len(emitted);actual_positive += len(truth)
        state_correct += int(((probs>=.5)==data['state']).sum());frames += len(probs)
        rows.append(dict(episode=ep,expected_count=len(truth),predicted_count=counter.count,
            exact_count=counter.count==len(truth),true_events=truth,predicted_events=emitted,
            matched_events=matched,missed_events=sorted(unmatched),extra_events=len(emitted)-len(matched)))
    return dict(episodes=len(ids),frames=frames,state_accuracy=state_correct/max(1,frames),
        exact_count_episodes=sum(r['exact_count'] for r in rows),
        exact_count_rate=float(np.mean([r['exact_count'] for r in rows])),
        event_precision=true_positive/max(1,predicted_positive),event_recall=true_positive/max(1,actual_positive),
        event_tp=true_positive,event_predictions=predicted_positive,event_targets=actual_positive,
        event_match_tolerance_saved_frames=6,threshold=threshold,rows=rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1800);p.add_argument('--batch',type=int,default=4)
    p.add_argument('--length',type=int,default=32);p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--vision-only',action='store_true');p.add_argument('--name',default='observer')
    a=p.parse_args();run=a.root/a.name;run.mkdir(exist_ok=False)
    random.seed(11282802);np.random.seed(11282802);torch.manual_seed(11282802);torch.set_num_threads(4)
    audit=json.loads((a.root/'data_audit.json').read_text());datasets={};groups=defaultdict(list)
    for m in audit['episodes']:
        with np.load(m['file']) as z:datasets[m['episode']]={k:z[k] for k in z.files}
        if m['split']=='fit':groups[m['K'],m['origin']].append(m['episode'])
    calibration=[sorted(v)[-1] for v in groups.values()]
    fit=[m['episode'] for m in audit['episodes'] if m['split']=='fit' and m['episode'] not in calibration]
    heldout=[m['episode'] for m in audit['episodes'] if m['split']=='holdout']
    assert len(fit)==60 and len(calibration)==12 and len(heldout)==24
    protocol=dict(fit=fit,calibration=calibration,heldout=heldout,
        image_size=audit['image_size'],camera_order=audit['cameras'],use_proprio=not a.vision_only,
        no_goal_count_time_or_simulator_input=True,selection='calibration only; holdout opened after model fixed',
        architecture='shared small RGB-D CNN, four-view fusion, causal GRU, pressed/released and displacement targets',
        gate_predeclared=dict(exact_count_rate=.90,event_precision=.98,event_recall=.95),
        steps=a.steps,seed=11282802)
    (run/'protocol.json').write_text(json.dumps(protocol,indent=2))
    device='cuda:0';model=VisualButtonObserver(use_proprio=not a.vision_only).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.0001)
    scaler=torch.amp.GradScaler('cuda');history=[];best=None;started=time.monotonic()
    positives={ep:np.flatnonzero(datasets[ep]['state']) for ep in fit}
    for step in range(1,a.steps+1):
        model.train();xs=[];ps=[];ys=[];ds=[]
        for _ in range(a.batch):
            ep=random.choice(fit);d=datasets[ep];n=len(d['state'])
            if random.random()<.75:
                anchor=int(random.choice(positives[ep]));start=max(0,min(n-a.length,anchor-random.randint(8,a.length-4)))
            else:start=random.randint(0,n-a.length)
            sl=slice(start,start+a.length)
            xs.append(encode_rgbd(d['rgb'][sl],d['depth_mm'][sl]));ps.append(torch.from_numpy(d['proprio'][sl]))
            ys.append(torch.from_numpy(d['state'][sl]).long());ds.append(torch.from_numpy(d['displacement_mm'][sl]))
        x=torch.stack(xs).to(device);proprio=torch.stack(ps).to(device)
        y=torch.stack(ys).to(device);displacement=torch.stack(ds).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            logits,disp,_=model(x,proprio)
            # Warmup prefix has no loss; context never includes future frames.
            ce=F.cross_entropy(logits[:,6:].reshape(-1,2),y[:,6:].reshape(-1),weight=torch.tensor([1.,2.],device=device))
            reg=F.smooth_l1_loss(disp[:,6:],displacement[:,6:])
            loss=ce+.04*reg
        scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        scaler.step(optimizer);scaler.update()
        if step%25==0:print('TRAIN',step,float(loss),flush=True)
        if step%200==0 or step==a.steps:
            model.eval();prob={ep:sequence_predictions(model,datasets[ep],device) for ep in calibration}
            # Threshold tuning uses calibration episodes, never heldout labels.
            trials=[score_probabilities(prob,datasets,calibration,t) for t in (.65,.75,.85,.95)]
            scored=max(trials,key=lambda v:(v['exact_count_rate'],v['event_precision']+v['event_recall'],v['state_accuracy']))
            quality=(scored['exact_count_rate'],scored['event_precision']+scored['event_recall'],scored['state_accuracy'])
            history.append(dict(step=step,loss=float(loss),**{k:v for k,v in scored.items() if k!='rows'}))
            if best is None or quality>best:
                best=quality;torch.save(dict(model=model.state_dict(),protocol=protocol,step=step,threshold=scored['threshold']),run/'model.pt')
                (run/'selected_calibration.json').write_text(json.dumps(scored,indent=2))
            (run/'history.json').write_text(json.dumps(history,indent=2));print('CALIBRATION',history[-1],flush=True)
    checkpoint=torch.load(run/'model.pt',map_location=device,weights_only=False);model.load_state_dict(checkpoint['model']);model.eval()
    # Selection is fixed before the independent observer holdout is evaluated.
    (run/'fixed_before_holdout.json').write_text(json.dumps(dict(step=checkpoint['step'],threshold=checkpoint['threshold']),indent=2))
    prob={ep:sequence_predictions(model,datasets[ep],device) for ep in heldout}
    result=score_probabilities(prob,datasets,heldout,checkpoint['threshold'])
    gate=protocol['gate_predeclared'];result['gate_passed']=all(result[k]>=v for k,v in gate.items())
    result['seconds']=time.monotonic()-started;result['model_step']=checkpoint['step']
    result['scope']='Heldout standard-expert sequences, not autonomous robot task success'
    (run/'holdout.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(run/'holdout_predictions.npz',**{str(k):v for k,v in prob.items()})
    print('OBSERVER COMPLETE',json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)


if __name__=='__main__':main()
