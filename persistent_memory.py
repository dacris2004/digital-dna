"""Digital DNA v0.3: transactional checkpoints and experience journal."""
import argparse
import json
import random
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict

from digital_dna import Agent, DNA, STIMULI

VERSION = 1


def pack(agent, rng):
    return json.dumps({'dna': asdict(agent.dna), 'q': agent.q,
                       'bond': agent.bond, 'visits': agent.visits,
                       'dopamine': agent.dopamine, 'stress': agent.stress,
                       'energy': agent.energy, 'rng': rng.getstate()}, allow_nan=False)


def unpack(payload):
    s = json.loads(payload)
    agent = Agent(DNA(**s['dna']))
    for key in ('q', 'bond', 'visits', 'dopamine', 'stress', 'energy'):
        setattr(agent, key, s[key])
    rng = random.Random()
    v, state, gaussian = s['rng']
    rng.setstate((v, tuple(state), gaussian))
    return agent, rng


@contextmanager
def transaction(path):
    with closing(sqlite3.connect(path, timeout=30)) as db:
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('BEGIN IMMEDIATE')
        with db:
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if version not in (0, VERSION):
                raise ValueError(f'Unsupported database schema: {version}')
            if version == 0:
                db.execute('CREATE TABLE agents (id TEXT PRIMARY KEY, favorite INTEGER NOT NULL, step INTEGER NOT NULL, state TEXT NOT NULL)')
                db.execute('CREATE TABLE experiences (agent_id TEXT NOT NULL REFERENCES agents(id), step INTEGER NOT NULL, stimulus INTEGER NOT NULL, reward INTEGER NOT NULL, PRIMARY KEY(agent_id, step))')
                db.execute('PRAGMA user_version=1')
            yield db


def advance(path, agent_id, steps, seed=None, favorite=None):
    """Advance a named agent atomically; seed and environment fixed at creation."""
    if not agent_id.strip() or steps < 0 or favorite not in (None, 0, 1, 2, 3):
        raise ValueError('Nonempty agent ID, nonnegative steps and favorite 0..3 required')
    with transaction(path) as db:
        row = db.execute('SELECT favorite, step, state FROM agents WHERE id=?', (agent_id,)).fetchone()
        if row is None:
            if seed is None or favorite is None:
                raise ValueError('New agents require seed and environment favorite')
            agent, rng, step = Agent(DNA()), random.Random(seed), 0
            db.execute('INSERT INTO agents VALUES (?, ?, ?, ?)', (agent_id, favorite, step, pack(agent, rng)))
        else:
            if seed is not None or favorite is not None:
                raise ValueError('Existing agent: omit seed and favorite to resume')
            favorite, step, payload = row
            agent, rng = unpack(payload)
        for _ in range(steps):
            # Balanced exposure, deterministic across restarts. Not autonomous choice.
            stimulus = step % len(STIMULI)
            reward = int(rng.random() < (.85 if stimulus == favorite else .25))
            agent.observe(stimulus, reward)
            step += 1
            db.execute('INSERT INTO experiences VALUES (?, ?, ?, ?)', (agent_id, step, stimulus, reward))
        db.execute('UPDATE agents SET step=?, state=? WHERE id=?', (step, pack(agent, rng), agent_id))
        return {'agent': agent_id, 'step': step, 'q': agent.q, 'bond': agent.bond,
                'visits': agent.visits, 'dopamine': agent.dopamine,
                'stress': agent.stress, 'energy': agent.energy,
                'preferred': STIMULI[max(range(len(STIMULI)), key=agent.q.__getitem__)] if len(set(agent.q)) > 1 else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db', default='digital_dna.sqlite3')
    p.add_argument('--agent', required=True)
    p.add_argument('--steps', type=int, default=0)
    p.add_argument('--seed', type=int)
    p.add_argument('--favorite', choices=list(STIMULI))
    a = p.parse_args()
    try:
        result = advance(a.db, a.agent, a.steps, a.seed,
                         None if a.favorite is None else STIMULI.index(a.favorite))
    except (ValueError, sqlite3.Error) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
