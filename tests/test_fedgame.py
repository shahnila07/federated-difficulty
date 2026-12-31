import numpy as np

from fedgame import DifficultyAgent, Player, fun_prob, play_sessions, run_federated, win_prob
from fedgame.agent import N_STATES, win_bucket
from fedgame.players import N_LEVELS


def test_harder_levels_are_harder_to_win():
    p = [win_prob(0.0, lv) for lv in range(N_LEVELS)]
    assert all(a > b for a, b in zip(p, p[1:]))


def test_fun_peaks_near_target_win_rate():
    assert fun_prob(0.65) > fun_prob(0.2)
    assert fun_prob(0.65) > fun_prob(0.99)


def test_state_index_in_range():
    for lv in range(N_LEVELS):
        for wr in (0.0, 0.5, 1.0):
            assert 0 <= DifficultyAgent.state(lv, wr) < N_STATES


def test_win_buckets():
    assert win_bucket(0.1) == 0 and win_bucket(0.6) == 1 and win_bucket(0.95) == 2


def test_level_stays_in_range():
    rng = np.random.default_rng(0)
    agent = DifficultyAgent(rng, epsilon=1.0)  # fully random actions
    _, level = play_sessions(agent, Player(rng), 500)
    assert 0 <= level < N_LEVELS


def test_federated_returns_table_of_right_shape():
    rng = np.random.default_rng(1)
    players = [Player(rng) for _ in range(5)]
    curve, q, sent = run_federated(players, rounds=3, games=5, rng=rng)
    assert len(curve) == 3
    assert q.shape == (N_STATES, 3)
    assert sent == 5 * 3 * q.size * 4
