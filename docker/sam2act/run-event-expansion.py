"""Prospective 75 paired new resets plus 12 paired resets per timing condition."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

P=Path('/workspace/sam2act/sam2act');S=Path('/workspace/docker/sam2act')
R=S/'long-event-expansion-20261130';OLD=S/'long-event-skills-20261128'
MODELS=dict(source='long_paired_actions_20261127_gt',learned='long_event_skills_20261128_v2_gt')
ENV={**os.environ,'OMP_NUM_THREADS':'4','LP_NUM_THREADS':'2','TF_CPP_MIN_LOG_LEVEL':'3','PYTHONUNBUFFERED':'1'}

def call(args,log):
    with log.open('w') as fp:subprocess.run(args,cwd=P,env=ENV,stdout=fp,stderr=subprocess.STDOUT,check=True)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    R.mkdir(exist_ok=True)
    # New base seed, disjoint from all previously reported data collection.
    resets=[dict(episode=3*j+k-1,K=k,origin=(j+k-1)%4,variation=4*(k-1)+(j+k-1)%4,seed=11300000+100*(3*j+k-1)) for j in range(25) for k in (1,2,3)]
    files=[P/'runs'/name/'model_plus_last.pth' for name in MODELS.values()]
    files += [OLD/'observer_vision/model.pt',OLD/'skill_selector.pt',S/'eval-event-skills.py',S/'eval-event-expansion.py',S/'collect-event-reset-fixtures.py',S/'run-event-expansion.py',
        P/'utils/event_counting.py',P/'utils/online_event_observer.py',P/'utils/skill_actions.py',P/'mvt/mvt_sam2.py',P/'mvt/mvt_sam2_single.py',P/'models/sam2act_agent.py',
        P/'libs/RLBench/rlbench/tasks/put_block_back_long.py',P/'libs/RLBench/rlbench/task_ttms/put_block_back_long.ttm']
    protocol=dict(models=MODELS,resets=resets,hashes={str(f):sha(f) for f in files},clean_episodes_per_K=25,
        timing_conditions=dict(pause=dict(episodes=12,decision_indices=[4,7,10],hold_physics_steps=20),slow=dict(episodes=12,path_advance_every=2)),
        timing_fixture_ids=list(range(12)),max_macro_decisions=25,memory_slots=24,
        data='Seeded reset fixtures only; NOT expert demonstrations or training data',
        policy_inputs='unchanged; simulator pose/count read only by independent reset checking and scoring',
        selection='All predetermined resets retained including failures. No fitting, threshold changes or checkpoint selection.',
        reset_tolerance=dict(block_pose=1e-4,button_pose=1e-4,arm_joints_rad=1e-3),
        planning_limit='RRT uses wall-time limits; matching initial states/seeds do not guarantee identical action trajectories.')
    path=R/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol,'Frozen protocol mismatch'
    else:path.write_text(json.dumps(protocol,indent=2))
    if not (R/'fixtures_complete.json').exists():
        call(['xvfb-run','-a','python',str(S/'collect-event-reset-fixtures.py'),'--root',str(R)],R/'collection.log')
    fixture_hashes={p.name:sha(p) for p in sorted((R/'fixtures').glob('*.pkl'))}
    freeze=R/'fixture_hashes.json'
    if freeze.exists():assert json.loads(freeze.read_text())==fixture_hashes
    else:freeze.write_text(json.dumps(fixture_hashes,indent=2))
    groups=[]
    for batch in range(5):
        order=['source','learned'] if batch%2==0 else ['learned','source']
        groups += [(f'{who}_normal_{batch:02d}',who,'normal',15*batch,15) for who in order]
    for timing in ('pause','slow'):
        groups += [(f'{who}_{timing}',who,timing,0,12) for who in ('source','learned')]
    result=dict(protocol='protocol.json',models=MODELS,groups={},started=time.strftime('%Y-%m-%d %H:%M:%S'),complete=False)
    for label,who,timing,start,n in groups:
        out=R/label;summary=out/'event_summary.json'
        if not summary.exists():
            if out.exists():raise RuntimeError(f'Partial run retained; inspect before resume: {out}')
            print('EVALUATING',label,flush=True)
            args=['xvfb-run','-a','python',str(S/'eval-event-expansion.py'),'--fixture-root',str(R/'fixtures'),'--timing',timing,
                '--event-root',str(OLD),'--observer-name','observer_vision','--event-output',str(out/'events'),'--controller',who,
                '--event-seed','11309991','--model-folder',str(P/'runs'/MODELS[who]),'--model-name','model_plus_last.pth',
                '--eval-datafolder',str(R/'fixtures'),'--data-source','memorybench','--tasks','put_block_back_long',
                '--start-episode',str(start),'--eval-episodes',str(n),'--episode-length','25','--log-name',f'event_expansion_20261130/{label}',
                '--device','0','--headless','--trace-decisions','--trace-dir',str(out/'val_traces')]
            call(args,R/f'{label}.log')
            call(['python',str(S/'summarize-event-skills.py'),'--audit',str(out)],out/'summary.log')
        data=json.loads(summary.read_text());assert data['completed_episodes']==n
        checks=json.loads((out/'reset_verification.json').read_text());assert len(checks)==n
        assert all(x['component_errors']['block']<=1e-4 and x['component_errors']['button']<=1e-4 and x['component_errors']['joints']<=1e-3 for x in checks)
        data['scope']='Prospective frozen evaluation; no training/selection on these resets'
        data.update(condition=timing,controller=who)
        result['groups'][label]=data
        (R/'progress.json').write_text(json.dumps(result,indent=2))
        print('COMPLETED',label,data['successes'],'/',n,flush=True)
    assert all(sha(Path(f))==h for f,h in protocol['hashes'].items())
    assert all(sha(R/'fixtures'/f)==h for f,h in fixture_hashes.items())
    result.update(complete=True,completed=time.strftime('%Y-%m-%d %H:%M:%S'),all_model_code_fixture_hashes_unchanged=True)
    (R/'result.json').write_text(json.dumps(result,indent=2));print('EXPANSION COMPLETE',flush=True)

if __name__=='__main__':main()
