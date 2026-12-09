# v0.4 — Autonomous Preference Engine

Run `python3 autonomous_preference.py` for JSON results, and `python3 -m unittest -v` for tests.

The experiment compares autonomous softmax selection with an exploration floor, forced balanced exposure with learning, and random selection without learning. Identical DNA, abstract stimuli A–D, 5 seeds, 100 agents per seed, 240 exposures, 6 arms (3,000 agent runs). Reward streams are independent per stimulus and matched across arms. Uniform rewards have probability 0.5; biased rewards have probability 0.85 for the environment target and 0.25 otherwise. Targets are balanced across stimuli.

Local run (rounded):

| Environment | Arm | Mean peak policy probability | Same unique top at steps 120 and 240 | Mean training reward |
|---|---|---:|---:|---:|
| Uniform | Autonomous | 53.54% | 33.2% | 49.85% |
| Uniform | Forced | 50.73% | 25.8% | 49.72% |
| Uniform | Control | 25% | 0% | 49.75% |
| Biased | Autonomous | 92.87% | 100% | 77.65% |
| Biased | Forced | 91.62% | 100% | 39.91% |
| Biased | Control | 25% | 0% | 39.95% |

In the uniform autonomous arm the final unique top counts were A=106, B=118, C=131, D=145. All 500 biased learning agents in each arm identified their environment target as unique top. The control had ties for all agents, not incorrect target choices. Peak probability is a policy output, not observed choice frequency; stability compares only two checkpoints, not every intermediate step. No confidence intervals or significance claims are made.

These results demonstrate reward-driven preference learning in a toy model, not intrinsic desire, sexual orientation, or consciousness. Reward probabilities and the learning mechanism are designed. The autonomous experiment is standalone and reuses the v0.2 agent; v0.3 SQLite checkpoints still use forced exposures. Integration of autonomous checkpointing, costs, and environmental change is future work. No real-person data or physical robot control is involved.

19 local unit tests passed (13 existing, 6 new).
