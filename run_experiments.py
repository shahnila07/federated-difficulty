"""Compares local, federated, federated with privacy noise, and central
learning for adaptive difficulty, and writes results to results/.

Usage: python run_experiments.py [--quick]
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fedgame import cold_start, make_players, run_central, run_federated, run_local
from fedgame.players import N_LEVELS, fun_prob, win_prob

RESULTS = Path(__file__).resolve().parent / "results"


def best_possible(players):
    """Fun rate if every player always got their ideal level (needs the
    hidden skill, so no real system can reach it)."""
    return float(np.mean([max(fun_prob(win_prob(p.skill, lv)) for lv in range(N_LEVELS)) for p in players]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_players = 20 if args.quick else 50
    rounds = 20 if args.quick else 40
    games = 10  # games each player plays per round
    seeds = [0] if args.quick else [0, 1, 2, 3, 4]
    RESULTS.mkdir(exist_ok=True)

    schemes = ["local", "federated", "federated_dp", "central"]
    curves = {s: [] for s in schemes}
    cold = {s: [] for s in ["no prior"] + schemes[1:]}
    ceiling, bytes_fed = [], 0

    for seed in seeds:
        for scheme in schemes:
            rng = np.random.default_rng(seed)
            players = make_players(n_players, rng)
            if scheme == "local":
                ceiling.append(best_possible(players))
                c, q = run_local(players, rounds, games, rng)
            elif scheme == "federated":
                c, q, bytes_fed = run_federated(players, rounds, games, rng)
            elif scheme == "federated_dp":
                c, q, _ = run_federated(players, rounds, games, rng, dp_noise=0.5)
            else:
                c, q = run_central(players, rounds, games, rng)
            curves[scheme].append(c)
            test_rng = np.random.default_rng(1000 + seed)
            if scheme == "local":
                cold["no prior"].append(cold_start(None, 200, 2 * games, test_rng))
            else:
                cold[scheme].append(cold_start(q, 200, 2 * games, test_rng))
        print(f"seed {seed} done")

    # learning curves
    plt.figure(figsize=(6.5, 4))
    for s in schemes:
        m = np.mean(curves[s], axis=0)
        plt.plot(np.arange(1, rounds + 1), m, label=s)
    plt.axhline(np.mean(ceiling), ls=":", color="gray", label="ideal (knows hidden skill)")
    plt.xlabel(f"round ({games} games per player per round)")
    plt.ylabel("share of games that were fun")
    plt.title(f"{n_players} players, mean of {len(seeds)} seeds")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS / "learning_curves.png", dpi=150)

    with open(RESULTS / "learning_curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round"] + schemes)
        means = {s: np.mean(curves[s], axis=0) for s in schemes}
        for r in range(rounds):
            w.writerow([r + 1] + [f"{means[s][r]:.4f}" for s in schemes])

    # cold start for new players
    print(f"\nfun in the first {2 * games} games of a new player:")
    with open(RESULTS / "cold_start.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["starting table", "mean_fun", "std_over_seeds"])
        for k, v in cold.items():
            w.writerow([k, f"{np.mean(v):.4f}", f"{np.std(v):.4f}"])
            print(f"  {k:14s} {np.mean(v):.3f}")

    plt.figure(figsize=(6, 4))
    plt.bar(list(cold), [np.mean(v) for v in cold.values()],
            yerr=[np.std(v) for v in cold.values()], capsize=3, color="#3b6ea5")
    plt.ylabel(f"share of fun games, first {2 * games} games")
    plt.title("New players: starting table matters")
    plt.tight_layout()
    plt.savefig(RESULTS / "cold_start.png", dpi=150)

    final = {s: np.mean([c[-5:] for c in curves[s]]) for s in schemes}
    print("\nmean fun over the last 5 rounds:")
    for s in schemes:
        print(f"  {s:14s} {final[s]:.3f}")
    print(f"  ideal          {np.mean(ceiling):.3f}")

    raw_log_bytes = n_players * rounds * games * 3 * 4  # state, action, reward per game
    print(f"\ndata sent per seed: federated {bytes_fed} bytes of model updates, "
          f"central about {raw_log_bytes} bytes of raw play logs")
    print(f"saved results to {RESULTS}")


if __name__ == "__main__":
    main()
