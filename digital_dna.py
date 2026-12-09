#!/usr/bin/env python3
"""Digital DNA v0.2. Abstract motivational states; no biological claims."""
import argparse
import csv
import json
import math
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from statistics import mean

STIMULI = 'ABCD'
MODELS = ('full', 'without_attachment', 'reward_only', 'no_learning')
COSTS = (0., .1, .2, .4, .6, .8, 1.)

@dataclass(frozen=True)
class DNA:
    alpha: float = .12
    bond_alpha: float = .035
    temperature: float = .15
    exploration: float = .08
    dopamine_gain: float = .25
    attachment_gain: float = .55
    curiosity_gain: float = .12
    stress_gain: float = .35
    homeostasis_gain: float = .60

class Agent:
    def __init__(self, dna):
        self.dna = dna
        self.q = [.5] * 4
        self.bond = [0.] * 4
        self.visits = [0] * 4
        self.dopamine = .5
        self.stress = .2
        self.energy = 1.

    def observe(self, action, reward):
        d = self.dna
        error = reward - self.q[action]
        self.q[action] += d.alpha * error
        self.bond[action] += d.bond_alpha * (reward - self.bond[action])
        self.visits[action] += 1
        self.dopamine = .85 * self.dopamine + .15 * (.5 + .5 * error)
        self.stress = .92 * self.stress + .08 * (1 - reward)

    def utility(self, action, cost, model, energy):
        d = self.dna
        if model == 'no_learning':
            return .5 - cost
        if model == 'reward_only':
            return self.q[action] - cost
        # All components are deliberately chosen model terms, not hormones.
        reward = self.q[action] * (1 + d.dopamine_gain * (self.dopamine - .5))
        attachment = d.attachment_gain * self.bond[action] * (1 - d.stress_gain * self.stress) if model == 'full' else 0.
        novelty = d.curiosity_gain / math.sqrt(1 + self.visits[action])
        energy_cost = cost * (1 + d.homeostasis_gain * (1-energy) + d.stress_gain * self.stress)
        return reward + attachment + novelty - energy_cost

    def probability(self, favorite, alternative, cost, model, energy):
        if cost > energy:  # hard energy budget shared by all models
            return 0.
        delta = self.utility(favorite, cost, model, energy) - self.utility(alternative, 0., model, energy)
        p = 1 / (1 + math.exp(-delta / self.dna.temperature))
        return (1-self.dna.exploration)*p + self.dna.exploration/2

    def choose_and_pay(self, favorite, alternative, cost, model, rng):
        """One actual action, respecting energy budget. No feedback in probe."""
        p = self.probability(favorite, alternative, cost, model, self.energy)
        if rng.random() < p:
            self.energy -= cost
            return favorite
        return alternative


def run(dna, seeds, agents, steps, extinction):
    rows = []
    for seed in seeds:
        rng = random.Random(seed)
        for i in range(agents):
            envfav = i % 4
            agent = Agent(dna)
            # Equal exposure to all stimuli, independent of model, reward schedule paired.
            for _ in range(steps//4):
                order = list(range(4)); rng.shuffle(order)
                for a in order:
                    agent.observe(a, int(rng.random() < (.85 if a == envfav else .25)))
            ranked = sorted(range(4), key=lambda a: (-agent.q[a], a))
            favorite, alternative = ranked[0], ranked[1]
            for phase in ('trained', 'extinction'):
                for energy in (1., .5):
                    for cost in COSTS:
                        # independent one-choice counterfactual trials from the same state;
                        # no accumulated cost across probes, no feedback, no parameter updates.
                        draw = rng.random()
                        for model in MODELS:
                            agent.energy = energy
                            p = agent.probability(favorite, alternative, cost, model, energy)
                            choice = agent.choose_and_pay(favorite, alternative, cost, model, FixedDraw(draw))
                            rows.append(dict(seed=seed, agent=i, phase=phase, model=model, energy=energy, cost=cost,
                                             preferred=STIMULI[favorite], alternative=STIMULI[alternative], environment_favorite=STIMULI[envfav],
                                             q_gap=agent.q[favorite]-agent.q[alternative], bond_gap=agent.bond[favorite]-agent.bond[alternative],
                                             dopamine=agent.dopamine, stress=agent.stress, probability=p,
                                             chose_preferred=int(choice==favorite), energy_after=agent.energy))
                if phase=='trained':
                    for _ in range(extinction//4):
                        order=list(range(4)); rng.shuffle(order)
                        for a in order: agent.observe(a, 0.)
    return rows

class FixedDraw:
    def __init__(self, value): self.value=value
    def random(self): return self.value


def summarize(rows, dna, seeds, agents, steps, extinction):
    groups={}
    for row in rows:
        key=(row['phase'], row['energy'], row['cost'], row['model'])
        groups.setdefault(key, []).append(row)
    results=[]
    for (phase, energy, cost, model), group in groups.items():
        rates=[mean(r['probability'] for r in group if r['seed']==s) for s in seeds]
        results.append(dict(phase=phase, energy=energy, cost=cost, model=model, n=len(group),
                            mean_probability=round(mean(r['probability'] for r in group),6),
                            observed_share=round(mean(r['chose_preferred'] for r in group),6),
                            seed_mean_min=round(min(rates),6),seed_mean_max=round(max(rates),6)))
    return dict(version='0.2', dna=asdict(dna), seeds=seeds, agents_per_seed=agents, agents_total=agents*len(seeds),
                training_steps=steps, extinction_steps=extinction, results=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--agents',type=int,default=100)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,123,2026,731,901])
    p.add_argument('--steps',type=int,default=240)
    p.add_argument('--extinction',type=int,default=240)
    p.add_argument('--attachment-gain',type=float,default=.55)
    p.add_argument('--out',type=Path,default=Path('results'))
    a=p.parse_args()
    if a.agents<1 or a.steps<4 or a.steps%4 or a.extinction<0 or a.extinction%4 or len(set(a.seeds))!=len(a.seeds) or not 0<=a.attachment_gain<=2:
        p.error('Positive agents; steps divisible by 4 and >=4; extinction divisible by 4; unique seeds; attachment gain 0..2.')
    dna=DNA(attachment_gain=a.attachment_gain)
    rows=run(dna,a.seeds,a.agents,a.steps,a.extinction)
    summary=summarize(rows,dna,a.seeds,a.agents,a.steps,a.extinction)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (a.out/'trials.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in summary['results']:
        if r['energy']==1 and r['phase']=='trained':
            print(f"cost={r['cost']:.1f} {r['model']:20} P={r['mean_probability']:.3f} observed={r['observed_share']:.3f}")

if __name__=='__main__': main()
