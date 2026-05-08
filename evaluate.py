"""
evaluate.py — Evaluation & Comparison Script
Gestion intelligente du trafic urbain — Partie 1

Usage:
    python evaluate.py                        # evaluate both scenarios
    python evaluate.py --scenario asymmetric
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from environment import IntersectionEnv
from agent import QLearningAgent, FixedTimingBaseline

SCENARIOS = {
    "balanced":   (0.4, 0.4, 0.4, 0.4),
    "asymmetric": (0.7, 0.7, 0.2, 0.2),
}


def evaluate_policy(env, policy, n_episodes=200, n_steps=300, greedy=True):
    """Run policy for n_episodes and return list of total rewards."""
    rewards = []
    avg_waits = []
    for _ in range(n_episodes):
        state = env.reset()
        s_idx = env.state_to_index(state)
        total_r = 0.0
        if hasattr(policy, "reset"):
            policy.reset()
        for _ in range(n_steps):
            action = policy.select_action(s_idx, greedy=greedy)
            state2, reward, _ = env.step(action)
            s_idx = env.state_to_index(state2)
            total_r += reward
        rewards.append(total_r)
        avg_waits.append(env.total_wait / max(env.step_count, 1))
    return np.array(rewards), np.array(avg_waits)


def run_evaluation(
    scenario:   str  = "balanced",
    n_eval:     int  = 200,
    n_steps:    int  = 300,
    seed:       int  = 0,
    output_dir: Path = Path("outputs"),
):
    output_dir.mkdir(exist_ok=True)
    lambdas = SCENARIOS[scenario]
    qtable_path = output_dir / f"qtable_{scenario}.npy"

    if not qtable_path.exists():
        print(f"  [!] Q-table not found at {qtable_path}. Run train.py first.")
        return

    env = IntersectionEnv(lambdas=lambdas, seed=seed)

    # Load Q-Learning agent
    agent = QLearningAgent(
        n_states=env.n_states, n_actions=env.n_actions, epsilon=0.0
    )
    agent.Q = np.load(qtable_path)

    # Fixed-timing baseline (period=10 steps)
    baseline = FixedTimingBaseline(period=10)

    print(f"\n  Evaluating — scenario: {scenario}")
    print(f"  Episodes: {n_eval} | Steps per episode: {n_steps}")

    ql_rewards, ql_waits     = evaluate_policy(env, agent,    n_eval, n_steps)
    bl_rewards, bl_waits     = evaluate_policy(env, baseline, n_eval, n_steps)

    print(f"\n  {'Policy':<20} {'Avg reward':>12} {'Std':>8} {'Avg wait/step':>15}")
    print(f"  {'-'*57}")
    print(f"  {'Q-Learning':<20} {ql_rewards.mean():>12.1f} {ql_rewards.std():>8.1f} "
          f"{ql_waits.mean():>15.2f}")
    print(f"  {'Fixed Timing':<20} {bl_rewards.mean():>12.1f} {bl_rewards.std():>8.1f} "
          f"{bl_waits.mean():>15.2f}")

    improvement = (bl_waits.mean() - ql_waits.mean()) / bl_waits.mean() * 100
    print(f"\n  Q-Learning reduces average wait by {improvement:.1f}% vs baseline.")

    # ── Plot comparison ───────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Policy Comparison — {scenario} scenario", fontsize=13)

    for ax, data_ql, data_bl, ylabel, title in [
        (axes[0], ql_rewards, bl_rewards,
         "Cumulative reward per episode", "Cumulative Reward Distribution"),
        (axes[1], ql_waits, bl_waits,
         "Avg vehicles waiting / step", "Average Queue Length"),
    ]:
        ax.boxplot([data_ql, data_bl], labels=["Q-Learning", "Fixed Timing"],
                   patch_artist=True,
                   boxprops=dict(facecolor="steelblue", alpha=0.6),
                   medianprops=dict(color="black", lw=2))
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    plot_path = output_dir / f"evaluation_{scenario}.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Evaluation plot saved → {plot_path}")

    return {
        "ql_mean": ql_rewards.mean(), "bl_mean": bl_rewards.mean(),
        "ql_wait": ql_waits.mean(),   "bl_wait": bl_waits.mean(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="all",
                        choices=["all"] + list(SCENARIOS.keys()))
    parser.add_argument("--n_eval",  type=int, default=200)
    parser.add_argument("--steps",   type=int, default=300)
    parser.add_argument("--seed",    type=int, default=0)
    parser.add_argument("--output",  default="outputs")
    args = parser.parse_args()

    out = Path(args.output)
    scenarios = list(SCENARIOS.keys()) if args.scenario == "all" else [args.scenario]
    for sc in scenarios:
        run_evaluation(sc, args.n_eval, args.steps, args.seed, out)