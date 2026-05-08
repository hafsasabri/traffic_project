"""
agent.py — Q-Learning Agent (from scratch)
Gestion intelligente du trafic urbain — Partie 1
"""

import numpy as np
import pickle
from typing import Tuple


class QLearningAgent:
    """
    Tabular Q-Learning agent for traffic light control.

    Parameters
    ----------
    n_states  : int   — total number of discrete states
    n_actions : int   — number of actions (2: KEEP / CHANGE)
    alpha     : float — learning rate  (0 < α ≤ 1)
    gamma     : float — discount factor (0 ≤ γ ≤ 1)
    epsilon   : float — initial exploration rate for ε-greedy
    eps_min   : float — minimum epsilon after decay
    eps_decay : float — multiplicative decay applied each episode
    """

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha:     float = 0.1,
        gamma:     float = 0.95,
        epsilon:   float = 1.0,
        eps_min:   float = 0.01,
        eps_decay: float = 0.995,
        seed:      int   = None,
    ):
        self.n_states  = n_states
        self.n_actions = n_actions
        self.alpha     = alpha
        self.gamma     = gamma
        self.epsilon   = epsilon
        self.eps_min   = eps_min
        self.eps_decay = eps_decay
        self.rng       = np.random.default_rng(seed)

        # Q-table initialised to zeros  (optimistic init can also be used)
        self.Q = np.zeros((n_states, n_actions), dtype=float)

        # Tracking
        self.episode_rewards: list = []
        self.episode_epsilons: list = []

    # ── Policy ────────────────────────────────────────────────────────────────
    def select_action(self, state_idx: int, greedy: bool = False) -> int:
        """ε-greedy action selection. If greedy=True, always exploit."""
        if not greedy and self.rng.random() < self.epsilon:
            return self.rng.integers(self.n_actions)
        return int(np.argmax(self.Q[state_idx]))

    # ── Update ────────────────────────────────────────────────────────────────
    def update(self, s: int, a: int, r: float, s_next: int):
        """
        Bellman update:
            Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)]
        """
        td_target = r + self.gamma * np.max(self.Q[s_next])
        td_error  = td_target - self.Q[s, a]
        self.Q[s, a] += self.alpha * td_error

    # ── Epsilon decay ─────────────────────────────────────────────────────────
    def decay_epsilon(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

    # ── Persistence ──────────────────────────────────────────────────────────
    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({"Q": self.Q, "epsilon": self.epsilon}, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.Q       = data["Q"]
        self.epsilon = data["epsilon"]


class FixedTimingBaseline:
    """
    Baseline policy: alternate N/S and E/W phases every `period` steps,
    with a single TRANS step inserted between each switch.
    """

    def __init__(self, period: int = 10):
        self.period   = period
        self._counter = 0
        self._phase   = 0   # 0 = NS active, 1 = EW active

    def select_action(self, state_idx: int, **_) -> int:
        """Return ACTION_CHANGE once every `period` steps, else ACTION_KEEP."""
        self._counter += 1
        if self._counter >= self.period:
            self._counter = 0
            return 1   # ACTION_CHANGE
        return 0       # ACTION_KEEP

    def reset(self):
        self._counter = 0
        self._phase   = 0