"""v0.6: persistent autonomous choices, energy and reward reversal."""
import argparse
import json
import math
import random
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass

from attachment_engine import Attachment, Bond
from digital_dna import Agent, DNA, STIMULI
from persistent_memory import pack, unpack

COSTS = (.12, .16, .18, .2)
RECHARGE = .10
SWITCH_STEP = 120
SCHEMA = 2


@dataclass
class State:
    agent: Agent
    rng: random.Random
    attachment: Attachment
    step: int = 0

    @classmethod
    def new(cls, seed):
        return cls(Agent(DNA()), random.Random(seed), Attachment())

    def encode(self):
        return json.dumps({'agent': json.loads(pack(self.agent, self.rng)),
                           'attachment': asdict(self.attachment), 'step': self.step},
                          allow_nan=False, sort_keys=True)

    @classmethod
    def decode(cls, payload):
        data = json.loads(payload)
        agent, rng = unpack(json.dumps(data['agent']))
        a = data['attachment']
        attachment = Attachment(a['rate'], a['decay'],
                                {p: Bond(**b) for p,b in a['bonds'].items()})
        return cls(agent, rng, attachment, data['step'])


def tick(state, stimulus=None, attention=0., action_bias=None):
    """Fixed synthetic environment reverses after 120 ticks; rest is an option."""
    if stimulus is not None and stimulus not in tuple(STIMULI):
        raise ValueError('Expected an abstract A-D cue')
    if not isinstance(attention,(int,float)) or not 0 <= attention <= 1:
        raise ValueError('Attention must be in [0,1]')
    if action_bias is not None and (set(action_bias)!=set(tuple(STIMULI)+('rest',)) or any(not isinstance(v,(int,float)) or not math.isfinite(v) or abs(v)>.25 for v in action_bias.values())):
        raise ValueError('Invalid bounded action bias')
    a = state.agent
    a.energy = min(1., a.energy + RECHARGE)
    target = 0 if state.step < SWITCH_STEP else 2
    state.attachment.elapse()
    choices = [i for i,c in enumerate(COSTS) if c <= a.energy] + [None]
    scores = [a.utility(i, COSTS[i], 'full', a.energy) +
              .2*state.attachment.value(STIMULI[i]) + (.08*(1+attention) if STIMULI[i] == stimulus else 0.) if i is not None
              else .25 + .5*(1-a.energy) for i in choices]
    if action_bias is not None:
        scores=[s+action_bias[STIMULI[i] if i is not None else 'rest'] for s,i in zip(scores,choices)]
    peak = max(scores)
    weights = [math.exp((s-peak)/a.dna.temperature) for s in scores]
    total = sum(weights)
    weights = [(1-a.dna.exploration)*w/total + a.dna.exploration/len(choices) for w in weights]
    choice = state.rng.choices(choices, weights=weights, k=1)[0]
    names=[STIMULI[i] if i is not None else 'rest' for i in choices]
    policy={'utilities':dict(zip(names,scores)),'probabilities':dict(zip(names,weights)),
            'expected_reward':a.q[choice] if choice is not None else None,
            'energy_after_recharge':a.energy}
    reward = None
    if choice is not None:
        a.energy -= COSTS[choice]
        reward = int(state.rng.random() < (.85 if choice == target else .25))
        a.observe(choice, reward)
        # Synthetic mutually accepted encounters only; no real persons.
        state.attachment.encounter(STIMULI[choice], reward, reward, True)
    state.step += 1
    return {'step': state.step, 'target': STIMULI[target],
            'action': STIMULI[choice] if choice is not None else 'rest',
            'reward': reward, 'energy': a.energy, 'policy':policy}


@contextmanager
def database(path):
    with closing(sqlite3.connect(path, timeout=30)) as db:
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('BEGIN IMMEDIATE')
        with db:
            v = db.execute('PRAGMA user_version').fetchone()[0]
            if v not in (0, SCHEMA):
                raise ValueError('Use a separate v0.6 database; unsupported schema')
            if v == 0:
                db.execute('CREATE TABLE adaptive_agents (id TEXT PRIMARY KEY, state TEXT NOT NULL)')
                db.execute('CREATE TABLE adaptive_events (id TEXT NOT NULL REFERENCES adaptive_agents(id), step INTEGER NOT NULL, event TEXT NOT NULL, PRIMARY KEY(id,step))')
                db.execute('PRAGMA user_version=2')
            yield db


def advance(path, name, steps, seed=None):
    if not isinstance(name,str) or not name.strip() or type(steps) is not int or steps < 0:
        raise ValueError('Nonempty agent name and nonnegative integer steps required')
    with database(path) as db:
        row = db.execute('SELECT state FROM adaptive_agents WHERE id=?',(name,)).fetchone()
        if row is None:
            if type(seed) is not int:
                raise ValueError('New agent requires integer seed')
            state = State.new(seed)
            db.execute('INSERT INTO adaptive_agents VALUES (?,?)',(name,state.encode()))
        else:
            if seed is not None:
                raise ValueError('Omit seed when resuming')
            state = State.decode(row[0])
        for _ in range(steps):
            event = tick(state)
            db.execute('INSERT INTO adaptive_events VALUES (?,?,?)',
                       (name,state.step,json.dumps(event,sort_keys=True)))
        db.execute('UPDATE adaptive_agents SET state=? WHERE id=?',(state.encode(),name))
        return {'step':state.step,'energy':state.agent.energy,'q':state.agent.q,
                'visits':state.agent.visits,'attachment':asdict(state.attachment),
                'preferred_peer':state.attachment.preferred()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db',default='adaptive.sqlite3')
    p.add_argument('--agent',required=True)
    p.add_argument('--steps',type=int,default=0)
    p.add_argument('--seed',type=int)
    args = p.parse_args()
    try:
        print(json.dumps(advance(args.db,args.agent,args.steps,args.seed),indent=2))
    except (ValueError,sqlite3.Error) as e:
        p.error(str(e))


if __name__ == '__main__':
    main()
