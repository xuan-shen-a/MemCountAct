"""Check legacy inference against saved executed inputs after optional routing."""
import json
import os
from pathlib import Path
import sys

os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
sys.path.insert(0,'/workspace/sam2act/sam2act')
import numpy as np
import torch
import config as exp_config
from sam2act.mvt import config as mvt_config
from sam2act.mvt.mvt_sam2 import MVT_SAM2
from sam2act.models.sam2act_agent import SAM2Act_Agent
from sam2act.utils.peract_utils import CAMERAS,IMAGE_SIZE,SCENE_BOUNDS

P=Path('/workspace/sam2act/sam2act');S=Path('/workspace/docker/sam2act');R=S/'long-event-skills-20261128'
os.chdir(P);torch.set_num_threads(4);torch.manual_seed(11282805)
source=P/'runs/long_paired_actions_20261127_gt'
cfg=exp_config.get_cfg_defaults();cfg.merge_from_file(str(source/'exp_cfg_plus.yaml'))
mvt=mvt_config.get_cfg_defaults();mvt.merge_from_file(str(source/'mvt_cfg_plus.yaml'))
net=MVT_SAM2(renderer_device='cuda:0',rank=0,**mvt).cuda()
agent=SAM2Act_Agent(network=net,image_resolution=[IMAGE_SIZE,IMAGE_SIZE],add_lang=mvt.add_lang,
    stage_two=mvt.stage_two,rot_ver=mvt.rot_ver,scene_bounds=SCENE_BOUNDS,cameras=CAMERAS,
    log_dir=str(R/'legacy_check'),use_memory=False,num_maskmem=24,**cfg.peract,**cfg.rvt)
agent.build(training=False,device='cuda:0')
weights=torch.load(source/'model_plus_last.pth',map_location='cpu',weights_only=False)['model_state']
net.load_state_dict(weights,strict=True);agent.eval();agent.load_clip()
folder=S/'long-paired-actions-20261127/candidate_val/val_traces/put_block_back_long/episode_0008'
rows=[json.loads(s) for s in (folder/'decisions.jsonl').read_text().splitlines()]
net.mvt1.reset_memory_bank();errors=[]
for row in rows[:3]:
    with np.load(folder/row['policy_input_file']) as z:
        keys=['low_dim_state','lang_goal_tokens']+[c+s for c in CAMERAS for s in ('_rgb','_point_cloud')]
        obs={key:torch.as_tensor(z[key][None,None],device='cuda:0') for key in keys}
    with torch.no_grad():action=agent.act(row['t'],obs).action
    error=float(np.max(np.abs(action-np.asarray(row['action']))));errors.append(error)
    assert error<2e-4,(row['t'],error)
report=dict(legacy_action_max_errors=errors,legacy_check_passed=True,skill_flag_default=mvt.skill_action_decoding,
    comparison='same recorded source-policy inputs and recurrent prefix; no simulator or planning nondeterminism',
    default_checkpoint_strict_load=True)
(R/'legacy_integration.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
