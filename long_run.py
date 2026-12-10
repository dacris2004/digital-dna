"""v1.9: reproducible paired long-run comparison of optional goal policy."""
import argparse
import json
from statistics import mean

from runtime_engine import World
from experiment_lab import scene
from multimodal import ACTIONS


def run(seed,steps,goals):
    w=World.new(seed)
    w.goals_enabled=goals
    counts={a:0 for a in ACTIONS}
    goal_counts={}
    rewards=0
    energy=0.
    blocked=0
    for i in range(steps):
        detected,features=scene(i)
        now=i*.5
        w.observe_visual(features)
        w.presence.observe(detected,now)
        w.audio.observe({'rms':.2 if i%2 else .05,'peak':.3,'zero_crossings':.1},now)
        e=w.tick(now=now)
        if not 0<=e['energy']<=1 or not 0<=e['pose']['x']<11 or not 0<=e['pose']['y']<11:
            raise RuntimeError('Simulation invariant violated')
        counts[e['action']]+=1
        goal_counts[e['goal']]=goal_counts.get(e['goal'],0)+1
        rewards+=e['reward'] or 0
        energy+=e['energy']
        blocked+=int(e['pose']['blocked'])
    # Check exact state restoration and continuation with no real-time inputs.
    other=World.decode(w.encode())
    if w.tick(now=steps*.5)!=other.tick(now=steps*.5) or w.encode()!=other.encode():
        raise RuntimeError('Checkpoint mismatch')
    return {'seed':seed,'goals':goals,'steps':steps,'actions':counts,'goals_selected':goal_counts,
            'reward_per_tick':rewards/steps,'mean_energy':energy/steps,'blocked_moves':blocked,
            'rest_share':counts['rest']/steps,'checkpoint_verified':True}


def benchmark(seeds=(42,123,731,901,2026),steps=1000):
    if type(steps) is not int or not 1<=steps<=10000:
        raise ValueError('Steps must be 1..10000')
    if not seeds or len(seeds)>20 or any(type(s) is not int for s in seeds) or len(set(seeds))!=len(seeds):
        raise ValueError('1..20 unique integer seeds required')
    rows=[run(s,steps,g) for s in seeds for g in (False,True)]
    summaries={}
    for g in (False,True):
        group=[r for r in rows if r['goals']==g]
        summaries['goals_on' if g else 'goals_off']={k:mean(r[k] for r in group) for k in ('reward_per_tick','mean_energy','rest_share')}
    return {'steps_per_seed_per_policy':steps,'seeds':list(seeds),'summary':summaries,'runs':rows,
            'scope':'Synthetic trajectories, no human data or hardware validation.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,123,731,901,2026])
    a=p.parse_args()
    print(json.dumps(benchmark(a.seeds,a.steps),indent=2))


if __name__=='__main__':
    main()
