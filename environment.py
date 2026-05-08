"""
simulation.py — Intersection Traffic Simulation Module
Gestion intelligente du trafic urbain — Partie 1
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Tuple, List


# ── Traffic light phases ──────────────────────────────────────────────────────
PHASE_NS   = 0   # North-South green
PHASE_EW   = 1   # East-West green
PHASE_TRANS = 2  # Transition (orange)

PHASE_NAMES = {PHASE_NS: "N/S Green", PHASE_EW: "E/W Green", PHASE_TRANS: "Transition"}

# ── Actions ───────────────────────────────────────────────────────────────────
ACTION_KEEP   = 0   # Keep current phase
ACTION_CHANGE = 1   # Switch to other main phase (via transition)

# ── State discretization ──────────────────────────────────────────────────────
MAX_QUEUE  = 4   # Max discrete queue level (0..4 → 5 levels)
N_PHASES   = 3   # Number of light phases


@dataclass
class IntersectionEnv:
    """
    4-branch intersection environment with stochastic arrivals (Poisson).

    State : (q_N, q_S, q_E, q_W, phase)
            Each queue ∈ {0,1,2,3,4}  (discretised)
            phase ∈ {0=NS, 1=EW, 2=TRANS}

    Action: 0 = KEEP, 1 = CHANGE

    Transition:
        - Vehicles arrive on each branch following Poisson(λ_i)
        - Green lanes discharge up to `flow_rate` vehicles per step
        - TRANS phase discharges nothing; next step forces switch to opposite main phase
    """

    lambdas: Tuple[float, ...] = (0.4, 0.4, 0.4, 0.4)   # (N, S, E, W) arrival rates
    flow_rate: int = 2       # vehicles discharged per green lane per step
    max_queue: int = MAX_QUEUE
    seed: int = None

    # Internal state
    queues: np.ndarray = field(init=False)
    phase: int = field(init=False)
    rng: np.random.Generator = field(init=False)
    _trans_pending: int = field(init=False)   # phase to switch to after TRANS

    # Statistics
    total_wait: int = field(init=False, default=0)
    step_count: int = field(init=False, default=0)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.reset()

    # ── Reset ─────────────────────────────────────────────────────────────────
    def reset(self) -> Tuple:
        self.queues = np.zeros(4, dtype=int)
        self.phase  = PHASE_NS
        self._trans_pending = -1
        self.total_wait = 0
        self.step_count = 0
        return self._get_state()

    # ── State encoding ────────────────────────────────────────────────────────
    def _get_state(self) -> Tuple:
        return tuple(self.queues.tolist()) + (self.phase,)

    def state_to_index(self, state: Tuple) -> int:
        """Convert state tuple to a single integer index."""
        q0, q1, q2, q3, p = state
        levels = self.max_queue + 1
        return (((q0 * levels + q1) * levels + q2) * levels + q3) * N_PHASES + p

    @property
    def n_states(self) -> int:
        return (self.max_queue + 1) ** 4 * N_PHASES

    @property
    def n_actions(self) -> int:
        return 2

    # ── Step ──────────────────────────────────────────────────────────────────
    def step(self, action: int) -> Tuple:
        """
        Execute one simulation step.
        Returns: (next_state, reward, done=False)
        """
        self.step_count += 1

        # 1. Resolve transition phase forced switch
        if self.phase == PHASE_TRANS:
            self.phase = self._trans_pending
            self._trans_pending = -1
            # During transition, no discharge, just arrivals
            self._arrivals()
            reward = self._reward()
            return self._get_state(), reward, False

        # 2. Apply action
        if action == ACTION_CHANGE:
            # Enter transition; remember where to go
            next_main = PHASE_EW if self.phase == PHASE_NS else PHASE_NS
            self._trans_pending = next_main
            self.phase = PHASE_TRANS
        # else: ACTION_KEEP → phase stays

        # 3. Discharge green lanes
        if self.phase == PHASE_NS:
            # N (index 0) and S (index 1) are green
            self.queues[0] = max(0, self.queues[0] - self.flow_rate)
            self.queues[1] = max(0, self.queues[1] - self.flow_rate)
        elif self.phase == PHASE_EW:
            # E (index 2) and W (index 3) are green
            self.queues[2] = max(0, self.queues[2] - self.flow_rate)
            self.queues[3] = max(0, self.queues[3] - self.flow_rate)
        # PHASE_TRANS: no discharge

        # 4. Random arrivals
        self._arrivals()

        # 5. Compute reward
        reward = self._reward()

        return self._get_state(), reward, False

    def _arrivals(self):
        """Add Poisson-distributed arrivals, capped at max_queue."""
        for i, lam in enumerate(self.lambdas):
            arrivals = self.rng.poisson(lam)
            self.queues[i] = min(self.max_queue, self.queues[i] + arrivals)

    def _reward(self) -> float:
        """
        Reward = negative total queue length.
        Minimising waiting vehicles → maximising this reward.
        Penalises standing in TRANS phase (wasted step) with extra -1.
        """
        wait = int(self.queues.sum())
        self.total_wait += wait
        penalty = -1 if self.phase == PHASE_TRANS else 0
        return -(wait + penalty)

    # ── Render ────────────────────────────────────────────────────────────────
    def render(self):
        q = self.queues
        print(f"Step {self.step_count:4d} | Phase: {PHASE_NAMES[self.phase]:12s} | "
              f"N={q[0]} S={q[1]} E={q[2]} W={q[3]} | Total wait={q.sum()}")