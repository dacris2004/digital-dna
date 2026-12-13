"""Paired seed comparisons with original policy and a separate reversal stress test."""
import json
import random
from statistics import mean
from runtime_engine import World
from adaptive_cognition import AdaptiveCognition
from experiment_lab import scene


def trajectory(seed,steps,mode):
    w=World.new(seed)
    w.goals_enabled=True
    w.environment.enabled=mode!='off'
    w.adaptive.enabled=mode=='adaptive'
    rewards=blocked=0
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
            raise RuntimeError('Simulation invariant violated')
        rewards+=e['reward'] or 0
        blocked+=int(e['pose']['blocked'])
        energy+=e['energy']
    a=w.adaptive.snapshot()
    result={'seed':seed,'mode':mode,'ticks':steps,'coverage':len(w.environment.cells),
            'reward_per_tick':rewards/steps,'mean_energy':energy/steps,'blocked_share':blocked/steps,
            'samples':a['samples'],'brier':a['brier']}
    copy=World.decode(w.encode())
    if w.tick(now=steps*.5)!=copy.tick(now=steps*.5) or w.encode()!=copy.encode():
        raise RuntimeError('Checkpoint mismatch')
    return {**result,'checkpoint_verified':True}


def reversal(seed,steps):
    """Fixed independent action stream; alternating reward regimes, no policy confound."""
    rng=random.Random(seed)
    a=AdaptiveCognition()
    q=[.5]*4
    for i in range(steps):
        action='ABCD'[i%4]
        j=i%4
        key='D/loud/detected' if (i//4)%2 else 'A/quiet/none_detected'
        # Reverse favored action every 100 ticks, with contextual signal.
        favorite=(i//100)%2*2
        p=.8 if j==favorite else .2
        if key.startswith('D') and j==1:
            p=.65
        reward=int(rng.random()<p)
        event={'step':i+1,'action':action,'reward':reward,'energy':.5,'pose':{'blocked':False}}
        a.observe(key,event,q)
        q[j]+=.12*(reward-q[j])
    return {'seed':seed,'samples':a.samples,'brier':a.snapshot()['brier']}


def benchmark(seeds=(42,123,731,901,2026),steps=1000):
    if not seeds or len(seeds)>20 or any(type(s) is not int for s in seeds) or len(set(seeds))!=len(seeds) or type(steps) is not int or not 1<=steps<=10000:
        raise ValueError('Expected 1..20 unique integer seeds and 1..10000 ticks')
    rows=[trajectory(seed,steps,mode) for seed in seeds for mode in ('off','v4','adaptive')]
    summary={}
    for mode in ('off','v4','adaptive'):
        group=[r for r in rows if r['mode']==mode]
        summary[mode]={k:mean(r[k] for r in group) for k in ('coverage','reward_per_tick','mean_energy','blocked_share')}
        summary[mode]['brier']={k:mean(r['brier'][k] for r in group if r['brier'][k] is not None)
                               if any(r['brier'][k] is not None for r in group) else None for k in group[0]['brier']}
    stress=[reversal(seed,steps) for seed in seeds]
    return {'total_ticks':len(rows)*steps,'summary':summary,'runs':rows,
            'reversal_samples':len(stress)*steps,
            'reversal_brier':{k:mean(r['brier'][k] for r in stress) for k in stress[0]['brier']},
            'scope':'Synthetic trajectories and pre-update probability errors, not human or real robot validation.'}


if __name__=='__main__':
    print(json.dumps(benchmark(),indent=2))
