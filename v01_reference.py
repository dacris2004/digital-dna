#!/usr/bin/env python3
"""Digital DNA v0.1: abstract preference-learning experiment (stdlib only)."""
import argparse
import csv
import json
import math
import random
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path

STIMULI = ('A', 'B', 'C', 'D')

@dataclass(frozen=True)
class DigitalDNA:
    learning_rate: float = 0.12
    temperature: float = 0.15
    exploration: float = 0.10
    initial_value: float = 0.5

class Agent:
    def __init__(self, dna, seed, learns=True):
        self.dna = dna
        self.rng = random.Random(seed)
        self.learns = learns
        self.q = [dna.initial_value] * len(STIMULI)

    def probabilities(self):
        d = self.dna
        m = max(self.q)
        weights = [math.exp((q-m)/d.temperature) for q in self.q]
        total = sum(weights)
        return [(1-d.exploration)*w/total+d.exploration/len(weights) for w in weights]

    def choose(self):
        return self.rng.choices(range(len(STIMULI)), weights=self.probabilities())[0]

    def observe(self, action, reward):
        if self.learns:
            self.q[action] += self.dna.learning_rate*(reward-self.q[action])

    def preference(self):
        p = self.probabilities()
        best = max(p)
        winners = [i for i, x in enumerate(p) if abs(x-best)<1e-10]
        return (STIMULI[winners[0]] if len(winners)==1 else 'tie', best)


def run_agent(dna, seed, fav, mode, learns, steps, probe, extinction):
    agent = Agent(dna, seed, learns)
    env = random.Random(seed+1)
    reward_probs = [0.5]*4 if mode=='equal' else [0.25]*4
    if mode=='varied':
        reward_probs[fav] = 0.85
    for t in range(steps):
        # Counterfactual draws for all options; paired controls share the same schedule.
        rewards = [int(env.random()<p) for p in reward_probs]
        action = agent.choose()
        agent.observe(action, rewards[action])
        if t+1==steps//2:
            mid, _ = agent.preference()
    pre, strength = agent.preference()
    pre_values = agent.q.copy()
    # No feedback is distinct from explicit zero reward: no update is made here.
    counts = Counter(STIMULI[agent.choose()] for _ in range(probe))
    nofeedback, nfstrength = agent.preference()
    # Extinction: chosen stimuli now explicitly return zero reward.
    for _ in range(extinction):
        agent.observe(agent.choose(), 0)
    post, poststrength = agent.preference()
    return {'mode':mode,'group':'learning' if learns else 'control', 'seed':seed,
            'environment_favorite':STIMULI[fav] if mode=='varied' else '',
            'mid_preference':mid,'preference':pre,'pre_probability':strength,
            'no_feedback_preference':nofeedback,'no_feedback_probability':nfstrength,
            'probe_preferred_share':counts[pre]/probe if pre!='tie' else None,
            'extinction_preference':post,'extinction_probability':poststrength,
            **{f'value_{s}':q for s,q in zip(STIMULI,pre_values)}}


def summarize(rows):
    n=len(rows)
    mean=lambda key: sum(r[key] for r in rows)/n
    return {'agents':n,'preferences':dict(Counter(r['preference'] for r in rows)),
            'mean_top_probability':round(mean('pre_probability'),4),
            'strong_preference_share':round(sum(r['pre_probability']>=0.5 for r in rows)/n,4),
            'mid_to_end_stable_share':round(sum(r['mid_preference']==r['preference']!='tie' for r in rows)/n,4),
            'matches_environment_share':round(sum(r['preference']==r['environment_favorite'] for r in rows)/n,4) if rows[0]['mode']=='varied' else None,
            'mean_top_probability_no_feedback':round(mean('no_feedback_probability'),4),
            'mean_top_probability_after_extinction':round(mean('extinction_probability'),4),
            'mean_probe_preferred_share':round(sum(r['probe_preferred_share'] for r in rows if r['probe_preferred_share'] is not None)/sum(r['probe_preferred_share'] is not None for r in rows),4) if any(r['probe_preferred_share'] is not None for r in rows) else None}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agents', type=int, default=100, help='agents per group per scenario')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--steps',type=int,default=240)
    parser.add_argument('--probe',type=int,default=100)
    parser.add_argument('--extinction',type=int,default=240)
    parser.add_argument('--out',type=Path,default=Path('results'))
    a=parser.parse_args()
    if a.agents<1 or a.steps<2 or a.probe<1 or a.extinction<0:
        parser.error('agents and probe must be positive, steps >= 2, extinction >= 0')
    dna=DigitalDNA()
    rng=random.Random(a.seed)
    rows=[]
    for mode in ('equal','varied'):
        for i in range(a.agents):
            seed=rng.randrange(2**50)
            # Balanced favored categories across heterogeneous environments.
            fav=i%4
            for learns in (True,False):
                rows.append(run_agent(dna,seed,fav,mode,learns,a.steps,a.probe,a.extinction))
    summary={'dna':asdict(dna),'seed':a.seed,'steps':a.steps,'probe':a.probe,'extinction':a.extinction,
             'groups':{f'{mode}_{group}':summarize([r for r in rows if r['mode']==mode and r['group']==group]) for mode in ('equal','varied') for group in ('learning','control')}}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (a.out/'agents.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
