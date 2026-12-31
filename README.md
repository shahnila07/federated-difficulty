# federated-difficulty

Adaptive game difficulty that learns from many players **without collecting their play data**, using federated reinforcement learning.

Games often adjust difficulty to keep players in "flow": not so easy that it is boring, not so hard that it is frustrating. Learning this well needs data from many players. Sending everyone's play logs to a server raises privacy questions, especially for children and for XR, where movement data can identify a person. This project tests whether federated learning can give most of the benefit while every player's data stays on their own device.

## The setup

* **Players** (simulated): each has a hidden skill that grows slowly with practice. The chance of winning depends on skill minus difficulty. Players have the most fun when they win about two games out of three.
* **On device agent**: a small Q learning agent with 30 states (difficulty level x recent win rate bucket) and 3 actions (easier, keep, harder). The reward is 1 if the next game was fun.
* **Training schemes**:

| Scheme | What leaves the device |
|---|---|
| local | nothing, each device learns alone |
| federated | only changes to the Q table, averaged by the server (FedAvg, weighted by visit counts) |
| federated_dp | as federated, but each update is clipped and Gaussian noise is added (differential privacy) |
| central | all raw play logs (best case for learning, worst for privacy) |

## Results

50 players, 40 rounds of 10 games each, mean of 5 random seeds. Run `python run_experiments.py` to reproduce.

**Share of games that were fun, last 5 rounds:**

| local | federated | federated_dp | central | ideal (knows hidden skill) |
|---|---|---|---|---|
| 0.612 | 0.620 | 0.581 | 0.628 | 0.915 |

**New players, share of fun in their first 20 games**, depending on the Q table their device starts with:

| no prior (empty table) | federated | federated_dp | central |
|---|---|---|---|
| 0.447 | 0.533 | 0.514 | 0.543 |

![learning curves](results/learning_curves.png)

## What I learned

* **Federated learning gets close to central learning** (0.620 against 0.628) without sharing raw data.
* **The biggest gain is for new players.** A device that starts from the shared federated table gives a new player about 9 percentage points more fun games than an empty table. This is the "cold start" problem that matters most in real games, where many players quit early.
* **Privacy noise has a cost.** Clipping and noise for differential privacy lower the result a bit (0.581 against 0.620). The noise level here (0.5) is not tuned to a formal privacy budget; that is a next step.
* **Federated is not cheaper in data.** In this setup the federated scheme sent about 720 KB of model updates per run, while the raw logs would be about 240 KB. The reason to use federated learning here is privacy, not bandwidth.
* **All schemes are far from the ideal (0.915).** The agent only sees the difficulty level and a rough win rate, which limits how well it can match each player. A better state, for example game time or number of retries, is an obvious next step.

The player model is simple and made for testing algorithms. It is not a model of real people, and real results would need a user study.

## How to run

```bash
pip install numpy matplotlib pytest
python run_experiments.py           # 5 seeds, full size
python run_experiments.py --quick   # a few seconds
python -m pytest -q tests
```

## Project structure

```
fedgame/players.py     simulated players (skill, win chance, fun)
fedgame/agent.py       on device Q learning agent for difficulty
fedgame/federated.py   local, federated, federated with DP, and central training
run_experiments.py     all experiments, writes results/
tests/                 unit tests
```

## Related work

This project applies ideas from my research on federated reinforcement learning to games:

* S. Rahim, L. Peng, "TinyFDRL-Enhanced Energy-Efficient Trajectory Design for Integrated Space-Air-Ground Networks," IEEE Internet of Things Journal, 2024.
* S. Rahim, X. Kong, F. Abdullah, "Navigating Ethical Boundaries in Federated Learning for Biomedical Research," Journal of Artificial Intelligence in Bioinformatics, 2025.

## License

MIT. See `LICENSE`.
