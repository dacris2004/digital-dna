"""Synthetic paired trajectories; compare initiative off/on, not human data."""
import json
from statistics import mean
from runtime_engine import World
from experiment_lab import scene


def benchmark(seeds=(42,123,731,901,2026),steps=1000):
    if not seeds or len(seeds)>20 or type(steps) is not int or not 1<=steps<=10000:
        raise ValueError('Expected 1..20 seeds and 1..10000 ticks')
    rows=[]
    for seed in seeds:
        for enabled in (False,True):
            w=World.new(seed)
            w.goals_enabled=True
            w.environment.enabled=enabled
            rewards=0
            followed=0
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
                followed+=int(w.environment.last_plan.get('followed',False))
            stats=w.environment.snapshot(steps*.5)
            copy=World.decode(w.encode())
            if w.tick(now=steps*.5)!=copy.tick(now=steps*.5) or w.encode()!=copy.encode():
                raise RuntimeError('Checkpoint mismatch')
            rows.append({'seed':seed,'initiative':enabled,'ticks':steps,
                         'coverage':len(stats['cells']),'contexts':stats['contexts_learned'],
                         'reward_per_tick':rewards/steps,'plan_followed_share':followed/steps if enabled else None,
                         'context_mae':stats['context_mae'],'baseline_mae':stats['baseline_mae'],
                         'checkpoint_verified':True})
    summaries={}
    for enabled in (False,True):
        group=[r for r in rows if r['initiative']==enabled]
        summaries['on' if enabled else 'off']={k:mean(r[k] for r in group) for k in ('coverage','contexts','reward_per_tick')}
        for k in ('context_mae','baseline_mae','plan_followed_share'):
            values=[r[k] for r in group if r[k] is not None]
            summaries['on' if enabled else 'off'][k]=mean(values) if values else None
    return {'total_ticks':len(rows)*steps,'summary':summaries,'runs':rows,
            'scope':'Synthetic observations and virtual movement; no real environment or human inference.'}


if __name__=='__main__':
    print(json.dumps(benchmark(),indent=2))
