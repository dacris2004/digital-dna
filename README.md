# Digital DNA v6.0 — Metacognitive Agent

**Experimental simulation, not physical robot control.**

New: [Uncertainty, calibration and strategy selection](docs/v6.0-metacognition.md).

v5.0: [Adaptive predictions, memory consolidation and evaluation](docs/v5.0-adaptive.md).

v4.0: [World model, conversation context and virtual initiative](docs/v4.0-world-model.md).

v3.1: [Record, transcribe and speak locally](docs/v3.1-voice.md).

v3.0: [Cognition, dialogue, planning and local deployment](docs/v3.0-cognition.md).

v2.0: [Multimodal runtime, feedback, voice and goals](docs/v2.0-multimodal.md).

v1.3: [Controlled attention experiments](docs/v1.3-lab.md).

v1.2: [Anonymous social perception and camera settings](docs/v1.2-social.md).

v1.1: [Live camera, visual memory and optional OpenCV](docs/v1.1-vision.md).

[Installation, dashboard, API, local LLM, Docker and ROS 2 telemetry](docs/v1.0-runtime.md).

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-web.txt
python -m unittest -v
python web_server.py
```

Open http://127.0.0.1:8765. The world starts paused. Use a maintained Python (3.12 recommended).

The original experiments remain below as historical documentation.

New: [Local LLM Advisor](docs/v0.9-llm.md).

v0.8: [Local Multimodal Perception](docs/v0.8-perception.md).

v0.7: [Synthetic Society](docs/v0.7-society.md).

v0.6: [Adaptive Persistent Engine](docs/v0.6-adaptation.md).

v0.5: [Artificial Attachment Engine](docs/v0.5-attachment.md).

v0.4: [Autonomous Preference Engine](docs/autonomous-preference.md) — controlled comparison of autonomous and forced exploration.

v0.3: [Persistent Memory Engine](docs/persistent-memory.md) — SQLite checkpoints, deterministic resume and experience journal.

## Current prototype

Run `python3 -m unittest -v` to validate all modules. Versions 0.5–0.9 are experimental software components; live hardware and real LLM validation remain outside CI. See the version documentation above.

## v0.2 reference experiment

Prototip experimental, Python 3.9+, fără dependențe externe. Nu necesită LLM sau API. Modelul nu reprezintă un sistem neuroendocrin biologic validat.

## Rulare

```sh
python3 digital_dna.py
python3 -m unittest -v
python3 digital_dna.py --attachment-gain 0 --out results-ablation
```

Rezultatele implicite sunt în `results/summary.json` și `results/trials.csv`. `v01_reference.py` păstrează codul anterior. Cinci semințe fixe, 100 agenți per sămânță, 240 expuneri de antrenare și 240 expuneri de extincție.

## Metodă

Fiecare agent primește expuneri echilibrate la patru stimuli abstracți. Un stimul, diferit între agenți, oferă recompensă binară cu probabilitate 0.85; ceilalți cu 0.25. Valoarea Q se actualizează cu rata 0.12; memoria asociativă B cu rata 0.035. Dopamina artificială este o medie a erorii de predicție transformate, stresul o medie a omisiunii recompensei. Curiozitatea este invers proporțională cu rădăcina numărului de expuneri plus unu. Homeostazia mărește costul sub buget energetic redus în modelul complet și cel fără atașament.

După antrenare, stimulul cu valoarea Q maximă este comparat cu următorul din clasament. Ambele opțiuni sunt testate fără feedback: nu se livrează recompensă și nu se actualizează valorile. Nu se presupune că agentul știe că recompensa viitoare va fi zero. Costul este plătit la alegere. Fiecare probă este independentă, cu stare și buget restabilite; nu simulează cheltuieli cumulative. Bugete 1 și 0.5; costuri absolute 0–1. Dacă un cost depășește bugetul, alegerea este interzisă. La buget 1, costul 0.4 înseamnă 40% din buget. Extincția constă în expuneri echilibrate cu recompensă explicit zero; identitatea stimulilor testați rămâne fixă.

Patru politici evaluate pe aceleași stări de antrenare, cu aceeași tragere aleatorie per probă: completă, fără termenul B, doar Q, fără învățare (utilitate constantă minus cost). Nu sunt patru populații independente. Politica fără învățare ignoră starea învățată. Politica softmax binară are 8% explorare uniformă; chiar și la diferențe mari de utilitate, unele alegeri sunt exploratorii. Expunerile sunt echilibrate, așadar termenul de curiozitate se anulează în comparația principală.

## Limite și interpretare

Coeficienții sunt ilustrativi, nu estimați din date biologice. Diferența între politici este în parte construită în formula utilității; nu este dovada apariției spontane a unei dorințe. Costul este artificial. Nu se măsoară emoții, conștiință, orientare sexuală sau relații umane. Modelul utilizează stimuli abstracți, fără date personale. Memoria este în RAM; persistența între sesiuni este rezervată versiunii 0.3. Testele sunt simulări, nu validare pe roboți fizici. Intervalele min/max pe semințe nu sunt intervale de încredere.

Următorul experiment: memorie persistentă în SQLite, expuneri alese autonom, buget acumulativ, comparație cu recompensă întârziată și sensibilitate la parametri.
