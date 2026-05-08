"""
train.py — Q-Learning Training Script
Gestion intelligente du trafic urbain — Partie 1

Usage:
    python train.py                          # balanced traffic
    python train.py --scenario asymmetric    # asymmetric load
    python train.py --episodes 3000 --alpha 0.2
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from environment import IntersectionEnv
from agent import QLearningAgent


# ── Scenario definitions ──────────────────────────────────────────────────────
SCENARIOS = {
    "balanced":    (0.4, 0.4, 0.4, 0.4),
    "asymmetric":  (0.7, 0.7, 0.2, 0.2),  # Heavy N/S, light E/W
}


def train(
    scenario:   str   = "balanced",
    episodes:   int   = 2000,
    steps:      int   = 300,
    alpha:      float = 0.1,
    gamma:      float = 0.95,
    epsilon:    float = 1.0,
    eps_min:    float = 0.01,
    eps_decay:  float = 0.995,
    seed:       int   = 42,
    output_dir: Path  = Path("outputs"),
):
    output_dir.mkdir(exist_ok=True)
    lambdas = SCENARIOS[scenario]
    print(f"\n{'='*60}")
    print(f"  Training Q-Learning | scenario={scenario} | episodes={episodes}")
    print(f"  λ={lambdas}  α={alpha}  γ={gamma}  ε₀={epsilon}")
    print(f"{'='*60}\n")

    env   = IntersectionEnv(lambdas=lambdas, seed=seed)
    agent = QLearningAgent(
        n_states  = env.n_states,
        n_actions = env.n_actions,
        alpha     = alpha,
        gamma     = gamma,
        epsilon   = epsilon,
        eps_min   = eps_min,
        eps_decay = eps_decay,
        seed      = seed,
    )

    episode_rewards  = []
    episode_epsilons = []

    for ep in range(1, episodes + 1):
        state  = env.reset()
        s_idx  = env.state_to_index(state)
        total_r = 0.0

        for _ in range(steps):
            action  = agent.select_action(s_idx)
            state2, reward, _ = env.step(action)
            s2_idx  = env.state_to_index(state2)
            agent.update(s_idx, action, reward, s2_idx)
            s_idx   = s2_idx
            total_r += reward

        agent.decay_epsilon()
        episode_rewards.append(total_r)
        episode_epsilons.append(agent.epsilon)

        if ep % 200 == 0:
            avg = np.mean(episode_rewards[-200:])
            print(f"  Episode {ep:4d}/{episodes} | ε={agent.epsilon:.4f} | "
                  f"Avg reward (last 200) = {avg:.1f}")

    # Save Q-table
    qtable_path = output_dir / f"qtable_{scenario}.npy"
    np.save(qtable_path, agent.Q)
    print(f"\n  Q-table saved → {qtable_path}")

    # ── Plots ─────────────────────────────────────────────────────────────────
    window = 100
    smoothed = np.convolve(episode_rewards, np.ones(window) / window, mode="valid")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"Q-Learning Training — {scenario} scenario", fontsize=13)

    # 1. Raw + smoothed reward
    ax = axes[0]
    ax.plot(episode_rewards, alpha=0.25, color="steelblue", label="Episode reward")
    ax.plot(range(window - 1, len(episode_rewards)), smoothed,
            color="steelblue", lw=2, label=f"Moving avg ({window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative reward")
    ax.set_title("Cumulative reward per episode")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Epsilon decay
    ax = axes[1]
    ax.plot(episode_epsilons, color="darkorange")
    ax.set_xlabel("Episode")
    ax.set_ylabel("ε (epsilon)")
    ax.set_title("Exploration rate decay")
    ax.grid(True, alpha=0.3)

    # 3. Q-table heatmap (first 50 states, both actions)
    ax = axes[2]
    q_slice = agent.Q[:50]
    im = ax.imshow(q_slice.T, aspect="auto", cmap="RdYlGn", origin="lower")
    ax.set_xlabel("State index (first 50)")
    ax.set_ylabel("Action  (0=KEEP, 1=CHANGE)")
    ax.set_yticks([0, 1])
    ax.set_title("Q-table (first 50 states)")
    fig.colorbar(im, ax=ax, shrink=0.8)

    fig.tight_layout()
    plot_path = output_dir / f"training_{scenario}.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Training plot saved → {plot_path}")

    return agent, episode_rewards


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Q-Learning traffic agent")
    parser.add_argument("--scenario",  default="balanced",
                        choices=list(SCENARIOS.keys()))
    parser.add_argument("--episodes",  type=int,   default=2000)
    parser.add_argument("--steps",     type=int,   default=300)
    parser.add_argument("--alpha",     type=float, default=0.1)
    parser.add_argument("--gamma",     type=float, default=0.95)
    parser.add_argument("--epsilon",   type=float, default=1.0)
    parser.add_argument("--eps_min",   type=float, default=0.01)
    parser.add_argument("--eps_decay", type=float, default=0.995)
    parser.add_argument("--seed",      type=int,   default=42)
    parser.add_argument("--output",    default="outputs")
    args = parser.parse_args()

    train(
        scenario   = args.scenario,
        episodes   = args.episodes,
        steps      = args.steps,
        alpha      = args.alpha,
        gamma      = args.gamma,
        epsilon    = args.epsilon,
        eps_min    = args.eps_min,
        eps_decay  = args.eps_decay,
        seed       = args.seed,
        output_dir = Path(args.output),
    )