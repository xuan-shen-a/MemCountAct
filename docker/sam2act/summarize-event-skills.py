"""Separate observed-event accuracy, button completion and full-task success."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True)
    a=p.parse_args();episodes=[]
    for folder in sorted((a.audit/'events').glob('episode*')):
        ep=int(folder.name.replace('episode',''))
        event_rows=[json.loads(s) for s in (folder/'events.jsonl').read_text().splitlines()]
        if not event_rows:continue
        decisions=a.audit/f'val_traces/put_block_back_long/episode_{ep:04d}/decisions.jsonl'
        if not decisions.exists():continue
        rows=[json.loads(s) for s in decisions.read_text().splitlines()]
        first=rows[0]['scoring_state'];last=rows[-1]['post_transition_scoring_state']
        end_path=decisions.parent/'episode.json'
        if not end_path.exists():continue
        end=json.loads(end_path.read_text());K=first['required_presses']
        true_events=[i for i,r in enumerate(event_rows) if r['scoring_only']['count']>(event_rows[i-1]['scoring_only']['count'] if i else 0)]
        predicted=[i for i,r in enumerate(event_rows) if r['event']]
        unmatched=set(true_events);matches=[]
        for i in predicted:
            near=[t for t in unmatched if abs(t-i)<=6]
            if near:
                t=min(near,key=lambda t:abs(t-i));unmatched.remove(t);matches.append([t,i])
        pickup=[r['t'] for r in rows if r['scoring_state']['_center_reached'] and r['post_transition_scoring_state']['press_count']<K and 'block' in r['post_transition_scoring_state']['grasped_object_names']]
        overpress=last['press_count']>K
        # Count goal met is separate from returning the block successfully.
        button_complete=last['press_count']==K and not pickup and not overpress
        selected=[r.get('policy_debug',{}).get('event_observer',{}).get('selection') for r in rows]
        selected=[r for r in selected if r is not None]
        compared=[r for r in selected if r['rule_agrees'] is not None]
        episodes.append(dict(episode=ep,K=K,success=bool(end['success']),button_complete=button_complete,
            true_count=int(last['press_count']),estimated_count=event_rows[-1]['estimated_count'],
            observer_final_exact=event_rows[-1]['estimated_count']==last['press_count'],
            events_true=len(true_events),events_predicted=len(predicted),event_tp=len(matches),matches=matches,
            physical_samples=len(event_rows),count_frame_correct=sum(r['estimated_count']==r['scoring_only']['count'] for r in event_rows),
            no_extra_physics_or_rng_change=all(r['no_extra_physics_or_numpy_rng_change'] for r in event_rows),
            premature_pickup=bool(pickup),first_premature_pickup=min(pickup) if pickup else None,
            extra_presses=overpress,decisions=len(rows),final_stage=last['stage'],error=end['error'],
            learned_vs_rule_agreement=sum(r['rule_agrees'] for r in compared),learned_vs_rule_comparisons=len(compared),
            motion_video=str(folder/'motion.mp4')))
    groups=defaultdict(list)
    for ep in episodes:groups[ep['K']].append(ep)
    tp=sum(r['event_tp'] for r in episodes);pred=sum(r['events_predicted'] for r in episodes);actual=sum(r['events_true'] for r in episodes)
    result=dict(episodes=episodes,completed_episodes=len(episodes),successes=sum(r['success'] for r in episodes),
        button_complete=sum(r['button_complete'] for r in episodes),
        observer_final_exact=sum(r['observer_final_exact'] for r in episodes),
        event_precision=tp/max(1,pred),event_recall=tp/max(1,actual),event_tp=tp,event_predictions=pred,event_targets=actual,
        count_frame_correct=sum(r['count_frame_correct'] for r in episodes),physical_samples=sum(r['physical_samples'] for r in episodes),
        premature_pickup=sum(r['premature_pickup'] for r in episodes),extra_presses=sum(r['extra_presses'] for r in episodes),
        by_K={str(k):dict(episodes=len(rs),successes=sum(r['success'] for r in rs),button_complete=sum(r['button_complete'] for r in rs),observer_final_exact=sum(r['observer_final_exact'] for r in rs)) for k,rs in groups.items()},
        scope='Official reset/action/success logic retained. Observer labels are separate scoring-only data. Development sets are not a fresh blind test.')
    (a.audit/'event_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='episodes'},indent=2))


if __name__=='__main__':main()
