# Digital DNA v0.3 — Persistent Memory Engine

Python 3.9+, standard library only. The v0.2 experiment remains unchanged.

## Usage

Create an agent and expose it to 97 stimuli:
```sh
python3 persistent_memory.py --agent alpha --seed 42 --favorite C --steps 97
```

Restart the process and resume the same agent:
```sh
python3 persistent_memory.py --agent alpha --steps 143
python3 persistent_memory.py --agent alpha --steps 0
python3 -m unittest -v
```

The default database is digital_dna.sqlite3. Use --db to choose another file.
Seed and environment favorite are required only on creation, and cannot be changed on resume.

## Design

The agents table stores the checkpoint, environment favorite and step number. The experiences table records stimulus and reward for every exposure, keyed by agent ID and step. DNA, Q values, associative memory, visits, motivational variables, energy and PRNG state are serialized as JSON. SQLite BEGIN IMMEDIATE serializes writers; checkpoint and experience journal commit together or roll back together. The schema version is checked before use.

## Validation

A local test compared 97 + 143 exposures with 240 uninterrupted exposures using seed 42 and environment favorite C. The final state, PRNG checkpoint and journal were exactly equal. The local run passed all 13 unit tests, including seven unchanged v0.2 tests and six persistence tests.

This is deterministic persistence within the tested Python runtime, not a demonstration of consciousness or biological attraction. The stimuli are abstract and scheduled in fixed round-robin order, with unequal reward probabilities. The environment favorite is not an explicitly assigned agent preference; it biases the rewards. The engine does not yet learn by selecting its own exposures, and energy is not consumed during training. No personal data is used. Back up the database separately from Git. Autonomous exploration and its comparison against forced exposures belong to v0.4.
