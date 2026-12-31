"""Training schemes for the difficulty agent.

  local       every device learns alone and never shares anything
  federated   devices learn locally, then send only their Q table changes;
              the server averages them (weighted by how often each entry was
              visited) and sends the new shared table back (FedAvg)
  federated_dp  as federated, but every device clips its update and adds
              Gaussian noise before sending it, for differential privacy
  central     every device sends its raw game log to a server, which
              learns from all of it (best case for learning, worst for privacy)
"""
import numpy as np

from .agent import DifficultyAgent, play_sessions
from .players import Player


def make_players(n, rng):
    return [Player(rng) for _ in range(n)]


def run_local(players, rounds, games, rng):
    agents = [DifficultyAgent(rng) for _ in players]
    curve = []
    for _ in range(rounds):
        curve.append(np.mean([play_sessions(a, p, games)[0] for a, p in zip(agents, players)]))
    return curve, None


def run_federated(players, rounds, games, rng, dp_noise=0.0, clip=1.0):
    global_q = DifficultyAgent(rng).q
    curve, bytes_sent = [], 0
    for _ in range(rounds):
        deltas, weights, fun = [], [], []
        for p in players:
            agent = DifficultyAgent(rng, q=global_q)
            f, _ = play_sessions(agent, p, games)
            fun.append(f)
            delta = agent.q - global_q
            if dp_noise > 0:
                norm = np.linalg.norm(delta)
                delta = delta * min(1.0, clip / (norm + 1e-12))
                delta = delta + rng.normal(0, dp_noise * clip, size=delta.shape)
                w = np.ones_like(delta)  # visit counts would leak information
            else:
                w = agent.visits
            deltas.append(delta)
            weights.append(w)
            bytes_sent += delta.size * 4
        deltas, weights = np.array(deltas), np.array(weights)
        if dp_noise > 0:
            global_q = global_q + deltas.mean(axis=0)
        else:
            total = weights.sum(axis=0)
            avg = (deltas * weights).sum(axis=0) / np.maximum(total, 1)
            global_q = global_q + avg
        curve.append(np.mean(fun))
    return curve, global_q, bytes_sent


def run_central(players, rounds, games, rng):
    """One shared agent learns from every player's games, as if all raw
    logs were uploaded to a server."""
    agent = DifficultyAgent(rng)
    curve = []
    for _ in range(rounds):
        curve.append(np.mean([play_sessions(agent, p, games)[0] for p in players]))
    return curve, agent.q


def cold_start(q, n_new, games, rng):
    """How much fun do brand new players have in their first games when the
    device starts from table q (or from zero if q is None)?"""
    fun = []
    for _ in range(n_new):
        agent = DifficultyAgent(rng, q=q)
        f, _ = play_sessions(agent, Player(rng), games)
        fun.append(f)
    return float(np.mean(fun))
