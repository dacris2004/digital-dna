"""Seed-matched virtual trajectories and fixed-stream calibration stress test."""
import json
import random
from statistics import mean
from runtime_engine import World
from experiment_lab import scene
from adaptive_cognition import AdaptiveCognition
from metacognition import Metacognition,STRATEGIES


def trajectory(seed,steps,enabled):
    w=World.new(seed)
    w.goals_enabled=w.environment.enabled=w.adaptive.enabled=True
    w.meta.enabled=enabled
    rewards=blocked=nonrest=0
    energy=0.
    for i in range(steps):
        t=i*.5
        detected,f=scene(i)
        w.observe_visual(f)
        w.presence.observe(detected,t)
        w.audio.observe({'rms':.2 if i%2 else .05,'peak':.3,'zero_crossings':.1},t)
        w.environment.observe_objects(['chair'] if i%3 else [],t)
        e=w.tick(now=t)
        if e['actuation'] or not 0<=e['energy']<=1 or not 0<=w.pose.x<11 or not 0<=w.pose.y<11:
            raise RuntimeError('Invariant violated')
        rewards+=e['reward'] or 0
        nonrest+=int(e['reward'] is not None)
        blocked+=int(e['pose']['blocked'])
        energy+=e['energy']
    m=w.meta.snapshot()
    result={'seed':seed,'metacognitive':enabled,'ticks':steps,'coverage':len(w.environment.cells),
            'reward_per_tick':rewards/steps,'mean_energy':energy/steps,'blocked_share':blocked/steps,
            'rewarded_actions':nonrest,'context_action_pairs':sum(len(v) for v in w.adaptive.contexts.values()),
            'brier':m['brier'],'ece':m['ece'],'drift_events':m['drift_events'],
            'strategy_ticks':{k:v['ticks'] for k,v in m['strategies'].items()}}
    clone=World.decode(w.encode())
    if clone.tick(now=steps*.5)!=w.tick(now=steps*.5) or clone.encode()!=w.encode():
        raise RuntimeError('Checkpoint mismatch')
    return {**result,'checkpoint_verified':True}


def stress(seed,steps):
    rng=random.Random(seed)
    a=AdaptiveCognition()
    m=Metacognition()
    q=[.5]*4
    first=[];last=[]
    for i in range(steps):
        j=i%4
        action='ABCD'[j]
        key='D/loud/detected' if (i//4)%2 else 'A/quiet/none_detected'
        # Known synthetic regime changes; not supplied to the estimator.
        p=.85 if j==(i//100)%2*2 else .15
        reward=int(rng.random()<p)
        u=m.assess(a,key,action,q[j])['uncertainty']
        if i<min(40,steps):first.append(u)
        if i>=max(0,steps-40):last.append(u)
        e={'step':i+1,'action':action,'reward':reward,'energy':.5,'pose':{'blocked':False}}
        m.observe(key,e,q,a,False)
        a.observe(key,e,q)
        q[j]+=.12*(reward-q[j])
    s=m.snapshot()
    if abs(s['brier']-a.snapshot()['brier']['ensemble'])>1e-12:
        raise RuntimeError('Prequential error accounting mismatch')
    return {'seed':seed,'samples':steps,'brier':s['brier'],'ece':s['ece'],
            'early_uncertainty':mean(first),'late_uncertainty':mean(last),'drift_events':s['drift_events']}


def benchmark(seeds=(42,123,731,901,2026),steps=1000):
    if not seeds or len(seeds)>20 or any(type(s) is not int for s in seeds) or len(set(seeds))!=len(seeds) or type(steps) is not int or not 1<=steps<=10000:
        raise ValueError('Expected 1..20 unique integer seeds and 1..10000 ticks')
    rows=[trajectory(s,steps,enabled) for s in seeds for enabled in (False,True)]
    summary={}
    for enabled in (False,True):
        group=[r for r in rows if r['metacognitive']==enabled]
        out={k:mean(r[k] for r in group) for k in ('coverage','reward_per_tick','mean_energy','blocked_share','context_action_pairs','rewarded_actions','drift_events')}
        for k in ('brier','ece'):
            values=[r[k] for r in group if r[k] is not None]
            out[k]=mean(values) if values else None
        out['strategy_ticks']={k:sum(r['strategy_ticks'][k] for r in group) for k in STRATEGIES}
        summary['v6' if enabled else 'v5']=out
    streams=[stress(s,steps) for s in seeds]
    return {'trajectory_ticks':len(rows)*steps,'fixed_stream_samples':len(streams)*steps,
            'summary':summary,'stress_summary':{k:mean(r[k] for r in streams) for k in ('brier','ece','early_uncertainty','late_uncertainty','drift_events')},
            'runs':rows,'scope':'Synthetic trajectories; uncertainty is a heuristic, not proof of reliable knowledge.'}


if __name__=='__main__':
    print(json.dumps(benchmark(),indent=2))
