"""A small Q learning agent that runs on the player's own device and
adjusts difficulty between games.

State:  current difficulty level (10) x recent win rate bucket (3)
Action: easier, keep, harder
Reward: 1 if the player had fun in the next game, else 0
"""
import numpy as np

from .players import N_LEVELS

N_BUCKETS = 3
N_STATES = N_LEVELS * N_BUCKETS
ACTIONS = (-1, 0, 1)


def win_bucket(win_rate):
    if win_rate < 0.45:
        return 0
    if win_rate > 0.8:
        return 2
    return 1


class DifficultyAgent:
    def __init__(self, rng, q=None, alpha=0.2, gamma=0.8, epsilon=0.05):
        self.rng = rng
        self.q = np.zeros((N_STATES, len(ACTIONS))) if q is None else q.copy()
        self.visits = np.zeros_like(self.q)
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon

    @staticmethod
    def state(level, win_rate):
        return level * N_BUCKETS + win_bucket(win_rate)

    def choose(self, s):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(ACTIONS)))
        row = self.q[s]
        best = np.flatnonzero(row == row.max())
        return int(self.rng.choice(best))

    def learn(self, s, a, r, s2):
        self.visits[s, a] += 1
        target = r + self.gamma * self.q[s2].max()
        self.q[s, a] += self.alpha * (target - self.q[s, a])


def play_sessions(agent, player, n_games, level=None, learn=True):
    """Plays n_games with one player. Returns the share of games that were fun
    and the final difficulty level."""
    level = N_LEVELS // 2 if level is None else level
    win_rate, fun = 0.5, 0
    for _ in range(n_games):
        s = agent.state(level, win_rate)
        a = agent.choose(s)
        level = int(np.clip(level + ACTIONS[a], 0, N_LEVELS - 1))
        won, had_fun = player.play(level)
        win_rate = 0.7 * win_rate + 0.3 * won  # recent win rate, kept on the device
        fun += had_fun
        if learn:
            agent.learn(s, a, float(had_fun), agent.state(level, win_rate))
    return fun / n_games, level
