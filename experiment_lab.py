"""v1.3: paired counterfactual benchmark using synthetic scene observations."""
import argparse
import json
from statistics import mean

from runtime_engine import World
from adaptive_engine import COSTS, RECHARGE
from digital_dna import STIMULI

DEFAULT_SEEDS=(42,123,731,901,2026)


def scene(step):
    # Alternating synthetic observation states; not collected from a camera.
    detected=(step//8)%2==0
    bin_id=(step//4)%4
    return detected,dict(brightness=.8 if bin_id>=2 else .2,
                         contrast=.2,motion=.1 if bin_id%2 else 0.,
                         red=.4,green=.4,blue=.4,edges=.1)


def paired_trial(seed,steps=240):
    if type(steps) is not int or not 1<=steps<=10000:
        raise ValueError('Steps must be 1..10000')
    world=World.new(seed)
    stats={'probes':0,'feasible':0,'attention_matches':0,'control_matches':0,
           'attention_only':0,'control_only':0,'both':0,'neither':0}
    for t in range(steps):
        detected,features=scene(t)
        now=t*.5
        world.observe_visual(features)
        world.presence.observe(detected,now)
        # Compare two policies on exactly the same state and PRNG.
        if world.presence.attention and world.presence.status(now)!='unknown':
            on,off=World.decode(world.encode()),World.decode(world.encode())
            cue=world.cue
            feasible=COSTS[STIMULI.index(cue)]<=min(1.,world.state.agent.energy+RECHARGE)
            a=on.tick(now=now,enable_attention=True)
            b=off.tick(now=now,enable_attention=False)
            stats['probes']+=1
            if feasible:
                stats['feasible']+=1
                ma,mb=a['action']==cue,b['action']==cue
                stats['attention_matches']+=int(ma)
                stats['control_matches']+=int(mb)
                stats['attention_only']+=int(ma and not mb)
                stats['control_only']+=int(mb and not ma)
                stats['both']+=int(ma and mb)
                stats['neither']+=int(not ma and not mb)
        # A fixed baseline trajectory; neither probe feeds back.
        world.tick(now=now,enable_attention=False)
    return {'seed':seed,**stats}


def benchmark(seeds=DEFAULT_SEEDS,steps=240):
    seeds=list(seeds)
    if not seeds or len(seeds)>100 or any(type(s) is not int for s in seeds) or len(set(seeds))!=len(seeds):
        raise ValueError('1..100 unique integer seeds required')
    rows=[paired_trial(seed,steps) for seed in seeds]
    totals={k:sum(r[k] for r in rows) for k in rows[0] if k!='seed'}
    n=totals['feasible']
    def rate(k):
        return totals[k]/n if n else None
    rates={'attention':rate('attention_matches'),'control':rate('control_matches')}
    rates['difference']=rates['attention']-rates['control'] if n else None
    return {'version':'1.3.0','steps_per_seed':steps,'seeds':seeds,
            'totals':totals,'cue_match_rates':rates,'per_seed':rows,
            'scope':'Synthetic paired probes; not independent observations or human preference evidence.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,nargs='+',default=list(DEFAULT_SEEDS))
    p.add_argument('--steps',type=int,default=240)
    a=p.parse_args()
    try:
        print(json.dumps(benchmark(a.seeds,a.steps),indent=2))
    except ValueError as exc:
        p.error(str(exc))


if __name__=='__main__':
    main()
