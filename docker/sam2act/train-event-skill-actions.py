"""Pilot: complete-episode coarse skill decoders, then balanced fine decoders.

Only the new skill-specific heatmap decoders are optimized. Existing SAM2,
spatial memory, state heads, rotation and gripper heads are frozen. Original GT
training memory writes are retained; no predicted count is written to SAM2.
"""
import argparse
from collections import defaultdict
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
sys.path.insert(0,'/workspace/sam2act/sam2act')
import numpy as np
import torch
import config as exp_config
from sam2act.mvt import config as mvt_config
from sam2act.mvt.mvt_sam2 import MVT_SAM2
from sam2act.models.sam2act_agent import SAM2Act_Agent
from sam2act.utils.peract_utils import CAMERAS,IMAGE_SIZE,SCENE_BOUNDS
from sam2act.utils.skill_actions import expert_action_skills,ACTION_SKILLS

P=Path('/workspace/sam2act/sam2act');S=Path('/workspace/docker/sam2act')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--coarse-steps',type=int,default=360)
    p.add_argument('--fine-steps',type=int,default=180);p.add_argument('--lr',type=float,default=.0001)
    p.add_argument('--require-observer-gate',action='store_true')
    p.add_argument('--init-model',type=Path,help='Continue only the new skill decoder tensors from a pilot checkpoint')
    p.add_argument('--buttons-only',action='store_true',help='Keep learned move/return branches unchanged; repair only up/down button branches')
    p.add_argument('--label-revision',choices=['pure_down','mixed_press_approach'],default='pure_down',help='mixed variant reproduces the retained first-stage prototype; final v2 uses pure_down')
    a=p.parse_args();os.chdir(P)
    if a.require_observer_gate and not json.loads((a.root/'observer/holdout.json').read_text())['gate_passed']:
        raise RuntimeError('Observer holdout did not pass; action coupling is not authorized by the experiment gate')
    a.run_dir.mkdir(exist_ok=False);random.seed(11282807);np.random.seed(11282807);torch.manual_seed(11282807);torch.set_num_threads(4)
    source=P/'runs/long_paired_actions_20261127_gt'
    cfg=exp_config.get_cfg_defaults();cfg.merge_from_file(str(source/'exp_cfg_plus.yaml'))
    cfg.peract.transform_augmentation=False;cfg.peract.lr=a.lr;cfg.peract.warmup_steps=0
    cfg.rvt.count_loss_weight=0.;cfg.rvt.phase_loss_weight=0.
    mvt=mvt_config.get_cfg_defaults();mvt.merge_from_file(str(source/'mvt_cfg_plus.yaml'))
    mvt.skill_action_decoding=True;mvt.memory_target_source='gt'
    (a.run_dir/'exp_cfg_plus.yaml').write_text(cfg.dump());(a.run_dir/'mvt_cfg_plus.yaml').write_text(mvt.dump())
    net=MVT_SAM2(renderer_device='cuda:0',rank=0,**mvt).cuda()
    source_state=torch.load(source/'model_plus_last.pth',map_location='cpu',weights_only=False)['model_state']
    status=net.load_state_dict(source_state,strict=False)
    assert not status.unexpected_keys and all('.skill_decoders.' in k for k in status.missing_keys)
    for branch in (net.mvt1,net.mvt2):branch.skill_decoders.initialize_from_legacy(branch.up0)
    if a.init_model:
        previous=torch.load(a.init_model,map_location='cpu',weights_only=False)['model_state']
        net.load_state_dict(previous,strict=True)
    def allowed(name):
        return '.skill_decoders.' in name and (not a.buttons_only or any(f'.branches.{i}.' in name for i in [1,2]))
    for name,param in net.named_parameters():param.requires_grad=allowed(name)
    agent=SAM2Act_Agent(network=net,image_resolution=[IMAGE_SIZE,IMAGE_SIZE],add_lang=mvt.add_lang,
        stage_two=mvt.stage_two,rot_ver=mvt.rot_ver,scene_bounds=SCENE_BOUNDS,cameras=CAMERAS,
        log_dir=str(a.run_dir/'train'),use_memory=True,num_maskmem=24,**cfg.peract,**cfg.rvt)
    agent.build(training=True,device='cuda:0');agent.scaler=torch.amp.GradScaler('cuda',init_scale=256.)
    spec=importlib.util.spec_from_file_location('compact',S/'compact-long-batches.py');compact=importlib.util.module_from_spec(spec);spec.loader.exec_module(compact)
    descriptions=compact.language_cache();manifest=json.loads((S/'long-data96-k123-20261124/manifest96.json').read_text())
    batches={};groups=defaultdict(list);fine_groups=defaultdict(list)
    for meta in manifest:
        ep=meta['episode'];raw=compact.load_episode(P/'data_memory/train96',meta,descriptions)
        labels=expert_action_skills(meta)
        if a.label_revision=='mixed_press_approach':
            first=meta['keyframes'].index(meta['cycles'][0]['press_keyframes'][0])-1
            last=meta['keyframes'].index(meta['cycles'][-1]['release_keyframes'][0])
            for j in range(first,last+1):labels[j]=1
            for cycle in meta['cycles']:labels[meta['keyframes'].index(cycle['release_keyframes'][0])]=2
        raw['skill_ids']=np.asarray(labels,dtype=np.int64)
        raw['sequence_lengths']=np.asarray([len(raw['skill_ids'])])
        raw['action_loss_weights']=np.where(np.isin(raw['skill_ids'],[1,2]),3.,1.).astype(np.float32)
        batches[ep]=raw;groups[meta['required_presses']].append(ep)
        for t,skill in enumerate(raw['skill_ids']):fine_groups[meta['required_presses'],int(skill)].append((ep,t))
    protocol=dict(source=str(source),train_episodes=96,read_memory_length=24,
        training_memory_writes='original GT; unchanged',new_counter_is_separate_from_SAM2_memory=True,
        trainable='only mvt1/mvt2 skill_decoders; legacy parameters frozen',
        action_skills=ACTION_SKILLS,coarse_steps=a.coarse_steps,fine_steps=a.fine_steps,lr=a.lr,
        init_model=str(a.init_model),buttons_only=a.buttons_only,label_revision=a.label_revision,
        coarse='complete causal episodes; all original keyframes; uniform K; press/release loss x3',
        fine='original stage-1 expert-centred noisy crop training; balanced K and skill; no memory update',
        evaluation='predicted coarse crop and original predicted memory writes; no expert crop or task state',
        source_gt_training_protocol_preserved=True)
    (a.run_dir/'full_episode_config.json').write_text(json.dumps(protocol,indent=2))
    all_steps=0;started=time.monotonic();updates=[]
    def tensors(raw):
        b={k:torch.as_tensor(v,device='cuda:0') for k,v in raw.items() if isinstance(v,np.ndarray) and v.dtype.kind not in ('O','U','S')}
        b.update(tasks=raw['tasks'],lang_goal=raw['lang_goal']);return b
    def optimize(stage,raw):
        nonlocal all_steps
        agent.train();net.sam2.eval();before_scale=agent.scaler.get_scale()
        # requires_grad=False does not freeze BatchNorm running statistics.
        # Keep legacy rotation/gripper normalization buffers identical too.
        for module in net.modules():
            if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()
        net.zero_grad(set_to_none=True)
        losses=agent.update(all_steps,tensors(raw),backprop=True,reset_log=True,eval_log=False)
        changed=[]
        for name,param in net.named_parameters():
            if param.grad is not None:
                assert '.skill_decoders.' in name and bool(torch.isfinite(param.grad).all()),name
                if bool(param.grad.abs().max()>0):changed.append(name)
        assert changed and np.isfinite(losses['total_loss'])
        row=dict(step=all_steps,stage=stage,total_loss=losses['total_loss'],
            optimizer_step_applied=agent.scaler.get_scale()>=before_scale,
            nonzero_gradient_parameters=changed,episode_idx=np.asarray(raw['episode_idx']).reshape(-1).tolist(),
            skill_ids=np.asarray(raw['skill_ids']).tolist(),memory_index=net.mvt1.curr_obs_idx,
            peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20)
        updates.append(row)
        with (a.run_dir/'updates.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if all_steps%10==0:print('SKILL TRAIN',stage,all_steps,losses['total_loss'],flush=True)
        all_steps+=1
    coarse_params=[p for n,p in net.named_parameters() if n.startswith('mvt1.') and allowed(n)]
    for p in net.mvt2.skill_decoders.parameters():p.requires_grad=False
    agent._optimizer=torch.optim.AdamW(coarse_params,lr=a.lr,weight_decay=.0001)
    agent._lr_sched=torch.optim.lr_scheduler.LambdaLR(agent._optimizer,lambda step:1.)
    coverage=list(range(96));random.shuffle(coverage)
    for step in range(a.coarse_steps):
        K=random.choice([1,2,3]);ep=coverage[step] if step<len(coverage) else random.choice(groups[K])
        optimize('coarse_full_episode',batches[ep])
        assert net.mvt1.curr_obs_idx==len(batches[ep]['skill_ids'])
    # Fine stage: frozen coarse features, standard target-centred training.
    for p in net.mvt1.skill_decoders.parameters():p.requires_grad=False
    for name,p in net.mvt2.named_parameters():p.requires_grad=allowed('mvt2.'+name)
    saved=(net.mvt1.state_action_conditioner,net.mvt1.aux_state_heads)
    net.mvt1.state_action_conditioner=None;net.mvt1.aux_state_heads=None
    agent.use_memory=False;net.use_memory=False;net.mvt1.use_memory=False
    agent._optimizer=torch.optim.AdamW([p for p in net.mvt2.skill_decoders.parameters() if p.requires_grad],lr=a.lr,weight_decay=.0001)
    agent._lr_sched=torch.optim.lr_scheduler.LambdaLR(agent._optimizer,lambda step:1.)
    try:
        for step in range(a.fine_steps):
            selections=[]
            for skill in ([1,2,1,2] if a.buttons_only else range(4)):selections.append(random.choice(fine_groups[random.choice([1,2,3]),skill]))
            keys=[k for k,v in batches[0].items() if isinstance(v,np.ndarray) and k not in ('sequence_lengths','lang_goal')]
            raw={k:np.stack([batches[ep][k][t] for ep,t in selections]) for k in keys}
            raw.update(tasks=['put_block_back_long']*len(selections),lang_goal=np.asarray([batches[ep]['lang_goal'][t] for ep,t in selections],dtype=object))
            optimize('fine_balanced_frames',raw)
    finally:
        net.mvt1.state_action_conditioner,net.mvt1.aux_state_heads=saved
        agent.use_memory=True;net.use_memory=True;net.mvt1.use_memory=True
    # Every old tensor must be identical. Buffers are checked as well.
    final=net.state_dict();modified=[name for name,value in source_state.items() if not torch.equal(value,final[name].cpu())]
    assert not modified,modified[:10]
    torch.save(dict(model_state=final,epoch=0,architecture='event skill pilot; explicit coarse/fine heatmap routing'),a.run_dir/'model_plus_last.pth')
    result=dict(complete=True,steps=all_steps,seconds=time.monotonic()-started,old_tensors_unchanged=True,
        default_model_switched=False,source_checkpoint_not_overwritten=True,
        optimizer_updates=sum(r['optimizer_step_applied'] for r in updates),
        action_skills=ACTION_SKILLS,scope='training completed; autonomous acceptance remains separate')
    (a.run_dir/'training_complete.json').write_text(json.dumps(result,indent=2));print('SKILL ACTION COMPLETE',result,flush=True)


if __name__=='__main__':main()
