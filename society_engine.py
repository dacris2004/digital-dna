"""v0.7: reproducible synthetic society with mutually accepted interactions."""
import argparse
import json
import random
from dataclasses import dataclass, field

from attachment_engine import Attachment, unit

COST = .15
RECHARGE = .08


@dataclass
class Peer:
    name: str
    openness: float
    energy: float = 1.
    attachment: Attachment = field(default_factory=Attachment)

    def __post_init__(self):
        if not isinstance(self.name,str) or not self.name.strip():
            raise ValueError('Nonempty synthetic ID required')
        unit(self.openness)
        unit(self.energy)

    def willingness(self, other):
        return min(1., self.openness + .5*self.attachment.value(other))


class Society:
    def __init__(self, peers, seed):
        self.peers = {p.name:p for p in peers}
        if len(peers) < 2 or len(self.peers) != len(peers):
            raise ValueError('At least two unique peers required')
        self.rng = random.Random(seed)
        self.step = 0

    def tick(self, prepared=()):
        # Shared agents may already have recharged and decayed in this tick.
        for p in self.peers.values():
            if p.name in prepared:
                continue
            p.energy = min(1.,p.energy+RECHARGE)
            p.attachment.elapse()
        # One proposal per tick, weighted by learned affinity and exploration.
        a = self.rng.choice(list(self.peers.values()))
        others = [p for p in self.peers.values() if p.name != a.name]
        b = self.rng.choices(others,weights=[.1+a.attachment.value(p.name) for p in others],k=1)[0]
        accepted_a = a.energy >= COST and self.rng.random() < a.willingness(b.name)
        accepted_b = b.energy >= COST and self.rng.random() < b.willingness(a.name)
        mutual = accepted_a and accepted_b
        reward = None
        if mutual:
            a.energy -= COST
            b.energy -= COST
            # Synthetic compatibility depends on openness similarity, not identity.
            reward = int(self.rng.random() < .2+.7*(1-abs(a.openness-b.openness)))
            a.attachment.encounter(b.name,reward,reward,True)
            b.attachment.encounter(a.name,reward,reward,True)
        self.step += 1
        return {'step':self.step,'a':a.name,'b':b.name,'accepted_a':accepted_a,
                'accepted_b':accepted_b,'mutual':mutual,'reward':reward}

    def summary(self):
        return {'step':self.step,'peers':{p.name:{'energy':p.energy,
                'preferred':p.attachment.preferred(),
                'bonds':{q:p.attachment.value(q) for q in p.attachment.bonds}}
                for p in self.peers.values()}}


def simulate(count=8,steps=500,seed=42):
    if type(count) is not int or count < 2 or count > 100 or type(steps) is not int or not 0 <= steps <= 100000:
        raise ValueError('2..100 agents, 0..100000 steps required')
    rng = random.Random(seed)
    society = Society([Peer(f'agent-{i}',rng.uniform(.35,.85)) for i in range(count)],seed)
    mutual = sum(society.tick()['mutual'] for _ in range(steps))
    return {'version':'0.7','seed':seed,'mutual_interactions':mutual,**society.summary()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--agents',type=int,default=8)
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--seed',type=int,default=42)
    a = p.parse_args()
    try:
        print(json.dumps(simulate(a.agents,a.steps,a.seed),indent=2))
    except ValueError as e:
        p.error(str(e))


if __name__ == '__main__':
    main()
