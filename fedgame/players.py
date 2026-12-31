"""Simulated players.

Each player has a hidden skill. The chance of winning a game depends on
skill minus difficulty. Players have the most fun when they win about
two games out of three: too easy is boring, too hard is frustrating.
Skill also grows slowly as the player practises.

This is a simple model for testing algorithms, not a model of real people.
"""
import numpy as np

N_LEVELS = 10
LEVEL_VALUE = np.linspace(-2.5, 2.5, N_LEVELS)  # how hard each difficulty level is
TARGET_WIN = 0.65
FUN_WIDTH = 0.25


def win_prob(skill, level):
    return 1.0 / (1.0 + np.exp(-1.0 * (skill - LEVEL_VALUE[level])))


def fun_prob(p_win):
    return 0.05 + 0.9 * np.exp(-(((p_win - TARGET_WIN) / FUN_WIDTH) ** 2))


class Player:
    def __init__(self, rng, skill=None, learn_rate=0.002):
        self.rng = rng
        self.skill = rng.normal(0.0, 1.2) if skill is None else skill
        self.learn_rate = learn_rate

    def play(self, level):
        """Plays one game. Returns (won, had_fun). The game only sees these
        two signals, never the hidden skill."""
        p = win_prob(self.skill, level)
        won = self.rng.random() < p
        had_fun = self.rng.random() < fun_prob(p)
        self.skill += self.learn_rate
        return bool(won), bool(had_fun)
