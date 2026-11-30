"""Audit final paired outcomes and distinguish execution from count accuracy."""
import hashlib
import json
import os
from pathlib import Path
from collections import Counter

os.environ.setdefault('MPLCONFIGDIR','/tmp/sam2act-expansion-audit-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path('/home/ubuntu/bishe/docker/sam2act/long-event-expansion-20261130')
d=json.loads((R/'result.json').read_text());assert d['complete'] and d['all_model_code_fixture_hashes_unchanged']
groups={}
for label,g in d['groups'].items():
    key=g['condition']+'_'+g['controller'];groups.setdefault(key,[]).extend(g['episodes'])
    checks=json.loads((R/label/'reset_verification.json').read_text())
    assert len(checks)==g['completed_episodes']
    assert all(x['component_errors']['block']<=1e-4 and x['component_errors']['button']<=1e-4 and x['component_errors']['joints']<=1e-3 for x in checks)
    assert all(x['no_extra_physics_or_rng_change'] for x in g['episodes'])
for condition,n in [('normal',75),('pause',12),('slow',12)]:
    for who in ['source','learned']:
        es=groups[condition+'_'+who]
        assert sorted(e['episode'] for e in es)==list(range(n))
        assert Counter(e['K'] for e in es)==Counter({1:n//3,2:n//3,3:n//3})
additional=json.loads((R/'additional_frozen_config_hashes.json').read_text())
assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==s for f,s in additional.items())
failed=[e for e in groups['normal_source'] if not e['success']]
failures=dict(episodes=failed,normal_baseline_failures=len(failed),
    premature_pickup=sum(e['premature_pickup'] for e in failed),extra_presses=sum(e['extra_presses'] for e in failed),
    final_observer_count_wrong=sum(not e['observer_final_exact'] for e in failed),
    interpretation='27 failures picked up the block before the required cycles;6 exceeded the target. These are recorded behaviors, not proof of a single neural cause.',
    count_metric_boundary='Observer accuracy measures the added visual observer against actual completed cycles. The source controller ignores this observer. This is NOT accuracy of the source auxiliary count head.',
    all_failed_records_retained=True,no_refitting_on_test=True)
(R/'failure_analysis.json').write_text(json.dumps(failures,indent=2))
timing={}
for who in ['source','learned']:
    normal={e['episode']:e for e in groups['normal_'+who]}
    for condition in ['pause','slow']:
        es=groups[condition+'_'+who]
        value=dict(physical_samples=sum(e['physical_samples'] for e in es),
            matched_normal_samples=sum(normal[e['episode']]['physical_samples'] for e in es))
        value['physical_sample_ratio']=value['physical_samples']/value['matched_normal_samples']
        if condition=='pause':
            interventions=json.loads((R/f'{who}_pause/timing_interventions.json').read_text())
            assert all(i['extra_physics_steps']==20 and not i['uses_ground_truth'] and i['decision'] in [4,7,10] for i in interventions)
            value.update(interventions=len(interventions),deliberately_added_physics_steps=sum(i['extra_physics_steps'] for i in interventions))
        timing[condition+'_'+who]=value
audit=dict(completed_robot_episodes=sum(len(es) for es in groups.values()),new_reset_fixtures=75,
    repeated_timing_resets=12,all_planned_ids_and_K_balances_passed=True,all_reset_tolerance_checks_passed=True,
    capture_itself_does_not_advance_physics_or_numpy_rng=True,additional_config_hashes_unchanged=len(additional),
    frozen_models_controller_task_and_fixtures_unchanged=True,infrastructure_recoveries=0 if not (R/'infrastructure_recoveries.json').exists() else len(json.loads((R/'infrastructure_recoveries.json').read_text())),
    timing=timing,note='Timing checks reuse12 of75 resets; they are not24 additional independent new resets.')
(R/'final_audit.json').write_text(json.dumps(audit,indent=2))
fig,axes=plt.subplots(2,1,figsize=(10,6.2),sharey=True)
for ax,who,title in zip(axes,['source','learned'],['Adapted baseline: leaves button after 2 of 3 cycles','Event + skills: completes 3 cycles and returns']):
    rows=[json.loads(x) for x in (R/f'{who}_normal_00/events/episode0002/events.jsonl').read_text().splitlines()]
    ax.step(range(len(rows)),[r['scoring_only']['count'] for r in rows],where='post',lw=2,label='Actual completed cycles')
    ax.step(range(len(rows)),[r['estimated_count'] for r in rows],where='post',ls='--',label='Visual observer count')
    ax.axhline(3,color='gray',ls=':',label='Goal=3');ax.set(title=title,ylabel='Completed cycles',yticks=[0,1,2,3],xlabel='Physical observations; each rollout has its own time axis');ax.grid(alpha=.2);ax.legend(loc='upper left')
fig.tight_layout();fig.savefig(R/'example-k3-counts.png',dpi=150);plt.close(fig)
print(json.dumps({k:v for k,v in audit.items() if k!='timing'},indent=2))
print(json.dumps(timing,indent=2))
