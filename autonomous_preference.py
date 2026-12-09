"""Digital DNA v0.4: controlled autonomous exploration of abstract stimuli."""
import argparse
import json
import math
import random
from statistics import mean

from digital_dna import Agent, DNA, STIMULI

MODES = ('autonomous', 'forced', 'control')
ENVIRONMENTS = ('uniform', 'biased')


def policy(agent, model='full'):
    """Four-way softmax with an explicit uniform exploration floor."""
    if model == 'no_learning':
        return [1 / len(STIMULI)] * len(STIMULI)
    scores = [agent.utility(a, 0., model, agent.energy) for a in range(len(STIMULI))]
    peak = max(scores)
    weights = [math.exp((s - peak) / agent.dna.temperature) for s in scores]
    total = sum(weights)
    e = agent.dna.exploration
    return [(1-e)*w/total + e/len(STIMULI) for w in weights]


def unique_top(values):
    peak = max(values)
    tied = [i for i, x in enumerate(values) if math.isclose(x, peak, abs_tol=1e-12, rel_tol=0.)]
    return tied[0] if len(tied) == 1 else None


def trial(seed, index, mode, environment, steps):
    if mode not in MODES or environment not in ENVIRONMENTS or steps < 8 or steps % 8:
        raise ValueError('Valid mode/environment and steps divisible by 8 required')
    dna = DNA()
    agent = Agent(dna)
    # Separate policy and reward streams. Each exposure uses the same potential
    # reward sequence for that stimulus across matched experimental arms.
    root = random.Random(f'{seed}:{index}')
    action_rng = random.Random(root.getrandbits(64))
    reward_rngs = [random.Random(root.getrandbits(64)) for _ in STIMULI]
    target = index % len(STIMULI)
    rates = [.5] * len(STIMULI) if environment == 'uniform' else [.85 if a == target else .25 for a in range(len(STIMULI))]
    visits = [0] * len(STIMULI)
    halfway = None
    rewards = 0
    model = 'no_learning' if mode == 'control' else 'full'
    for t in range(steps):
        if mode == 'forced':
            action = t % len(STIMULI)
        else:
            action = action_rng.choices(range(len(STIMULI)), weights=policy(agent, model), k=1)[0]
        reward = int(reward_rngs[action].random() < rates[action])
        visits[action] += 1
        rewards += reward
        if mode != 'control':
            agent.observe(action, reward)
        if t+1 == steps//2:
            halfway = unique_top(policy(agent, model))
    probabilities = policy(agent, model)
    top = unique_top(probabilities)
    # Probe does not modify the agent or return new rewards.
    return {'top': top, 'stable': top is not None and top == halfway,
            'target_match': top == target if environment == 'biased' else None,
            'peak_probability': max(probabilities), 'mean_reward': rewards/steps,
            'visits': visits}


def experiment(seeds, agents, steps):
    if not seeds or len(set(seeds)) != len(seeds) or agents < 4 or agents % 4:
        raise ValueError('Unique seeds and positive agent count divisible by 4 required')
    results = []
    for env in ENVIRONMENTS:
        for mode in MODES:
            rows = [trial(seed, i, mode, env, steps) for seed in seeds for i in range(agents)]
            n = len(rows)
            results.append({'environment': env, 'mode': mode, 'n': n,
                            'mean_peak_probability': mean(r['peak_probability'] for r in rows),
                            'stable_share': mean(r['stable'] for r in rows),
                            'mean_reward': mean(r['mean_reward'] for r in rows),
                            'target_match_share': mean(r['target_match'] for r in rows) if env == 'biased' else None,
                            'preferred_counts': {**{s: sum(r['top'] == i for r in rows) for i, s in enumerate(STIMULI)},
                                                 'tie': sum(r['top'] is None for r in rows)},
                            'mean_visits': [mean(r['visits'][i] for r in rows) for i in range(len(STIMULI))]})
    return {'version': '0.4', 'seeds': seeds, 'agents_per_seed': agents, 'steps': steps, 'results': results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 731, 901, 2026])
    p.add_argument('--agents', type=int, default=100)
    p.add_argument('--steps', type=int, default=240)
    args = p.parse_args()
    try:
        print(json.dumps(experiment(args.seeds, args.agents, args.steps), indent=2))
    except ValueError as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
