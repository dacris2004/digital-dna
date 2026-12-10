"""Deterministic synthetic cognitive integration checks."""
import json
from runtime_engine import World
from cognition import plan_route
from experiment_lab import scene


def benchmark(seeds=(42,123,731,901,2026),steps=500):
    rows=[]
    for seed in seeds:
        w=World.new(seed)
        w.goals_enabled=True
        plans=0
        for i in range(steps):
            detected,f=scene(i)
            w.observe_visual(f)
            w.presence.observe(detected,i*.5)
            w.audio.observe({'rms':.2 if i%2 else .05,'peak':.3,'zero_crossings':.1},i*.5)
            w.tick(now=i*.5)
            a=w.cognition.audits[-1]
            probs=a['policy']['probabilities']
            if abs(sum(probs.values())-1)>1e-10 or probs[a['action']]<=0:
                raise RuntimeError('Invalid decision audit')
            if i%50==0:
                before=w.encode()
                p=plan_route(w.pose,w.state.agent.energy,8,8)
                if p['executed'] or w.encode()!=before:
                    raise RuntimeError('Planner mutated state')
                plans+=int(p['found'])
        copy=World.decode(w.encode())
        if copy.tick(now=steps*.5)!=w.tick(now=steps*.5) or copy.encode()!=w.encode():
            raise RuntimeError('Checkpoint mismatch')
        c=w.cognition.snapshot()
        rows.append({'seed':seed,'audited_ticks':steps,'plans_found':plans,'concepts':len(c['concepts']),
                     'mae':c['mean_absolute_prediction_error'],'checkpoint_verified':True})
    return {'steps_per_seed':steps,'runs':rows,'total_ticks':len(seeds)*steps,
            'scope':'Synthetic integration checks; not cognitive or biological validation.'}


if __name__=='__main__':
    print(json.dumps(benchmark(),indent=2))
