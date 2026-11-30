"""Fit the high-level next-skill decision on valid expert release prefixes.

Counterfactual goals supervise SKILL CHOICE ONLY. They never relabel an old
expert motor action as a different valid action. Counting arithmetic is an
explicit input prior; selection itself is learned, with no legal-action mask.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,'/workspace/sam2act/sam2act')
from sam2act.utils.event_counting import SkillSelector


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    torch.manual_seed(11282803);torch.set_num_threads(2)
    audit=json.loads((a.root/'data_audit.json').read_text());rows=[]
    for m in audit['episodes']:
        if m['split']!='fit':continue
        rows.append(dict(episode=m['episode'],count=0,goal=m['K'],center=False,active=False,label=0))
        # Initial button-ready prefix and each fully released prefix. Alternate
        # goals are legal here because a completed prefix is shared.
        for count in range(m['K']+1):
            for goal in range(max(1,count),4):
                rows.append(dict(episode=m['episode'],count=count,goal=goal,center=True,active=False,label=2 if count==goal else 1))
    model=SkillSelector();optimizer=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.0001)
    count=torch.tensor([r['count'] for r in rows]);goal=torch.tensor([r['goal'] for r in rows])
    center=torch.tensor([r['center'] for r in rows]);active=torch.tensor([r['active'] for r in rows])
    labels=torch.tensor([r['label'] for r in rows]);history=[]
    for step in range(1200):
        confidence=.7+.3*torch.rand(len(rows));optimizer.zero_grad()
        logits=model(count,goal,center,active,confidence)
        loss=F.cross_entropy(logits,labels);loss.backward();optimizer.step()
        if step%100==0:history.append(dict(step=step,loss=float(loss),accuracy=float((logits.argmax(-1)==labels).float().mean())))
    model.eval();grid=[]
    for center_flag in (False,True):
        for K in (1,2,3):
            for c in range(K+1) if center_flag else (0,):
                with torch.no_grad():
                    probs=model(torch.tensor([c]),torch.tensor([K]),torch.tensor([center_flag]),torch.tensor([False]),torch.tensor([1.])).softmax(-1)[0]
                expected=0 if not center_flag else 2 if c==K else 1
                grid.append(dict(count=c,goal=K,center=center_flag,prediction=int(probs.argmax()),expected=expected,probabilities=probs.tolist()))
    torch.save(dict(model=model.state_dict(),inputs='estimated count, language K, remaining count, estimated center flag, cycle-active, confidence',arithmetic_prior='remaining = K-count',selection='learned MLP; no mask or if-count-goal dispatch'),a.root/'skill_selector.pt')
    result=dict(all_valid_branches_correct=all(r['prediction']==r['expected'] for r in grid),grid=grid,history=history,
        scope='Structured-state decision check, not image perception or autonomous task success',
        counterfactual_labels='high-level skill only; no fabricated motor actions',train_rows=len(rows))
    (a.root/'skill_selector.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
