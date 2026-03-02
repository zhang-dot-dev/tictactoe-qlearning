"""
Q-Learning Agent for Tic-Tac-Toe.

Uses a Q-table (dictionary) mapping (state, action) pairs to Q-values.
Supports epsilon-greedy exploration with decay, learning rate scheduling,
and model save/load via pickle.
"""

import random
import pickle
import os
import numpy as np
from collections import defaultdict
from game_env import TicTacToeEnv


class QLearningAgent:
    """Tabular Q-Learning agent for two-player board games."""

    def __init__(
        self,
        player_id: int = 1,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.99995,
        alpha_min: float = 0.01,
        alpha_decay: float = 0.99999,
    ):
        self.player_id = player_id
        self.alpha = alpha
        self.alpha_initial = alpha
        self.alpha_min = alpha_min
        self.alpha_decay = alpha_decay
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_initial = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.q_table: dict[tuple, float] = defaultdict(float)
        self.training_history = []

    def get_q_value(self, state: tuple, action: int) -> float:
        """Retrieve Q-value for a state-action pair."""
        return self.q_table[(state, action)]

    def get_q_values_for_state(self, state: tuple, valid_actions: list) -> dict:
        """Return Q-values for all valid actions in a given state."""
        return {a: self.q_table[(state, a)] for a in valid_actions}

    def choose_action(self, state: tuple, valid_actions: list, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.
        During evaluation (training=False), always picks the greedy action.
        """
        if not valid_actions:
            return -1

        if training and random.random() < self.epsilon:
            return random.choice(valid_actions)

        q_values = {a: self.q_table[(state, a)] for a in valid_actions}
        max_q = max(q_values.values())
        best_actions = [a for a, q in q_values.items() if q == max_q]
        return random.choice(best_actions)

    def update(self, state: tuple, action: int, reward: float,
               next_state: tuple, next_valid_actions: list, done: bool):
        """
        Q-Learning update rule:
        Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') - Q(s,a)]
        """
        current_q = self.q_table[(state, action)]

        if done or not next_valid_actions:
            target = reward
        else:
            future_q = max(self.q_table[(next_state, a)] for a in next_valid_actions)
            target = reward + self.gamma * future_q

        self.q_table[(state, action)] = current_q + self.alpha * (target - current_q)

    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def decay_alpha(self):
        """Decay learning rate."""
        self.alpha = max(self.alpha_min, self.alpha * self.alpha_decay)

    def reset_params(self):
        """Reset epsilon and alpha to initial values."""
        self.epsilon = self.epsilon_initial
        self.alpha = self.alpha_initial

    def save(self, filepath: str):
        """Save Q-table to file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        data = {
            "q_table": dict(self.q_table),
            "player_id": self.player_id,
            "training_history": self.training_history,
        }
        with open(filepath, "wb") as f:
            pickle.dump(data, f)

    def load(self, filepath: str):
        """Load Q-table from file."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        self.q_table = defaultdict(float, data["q_table"])
        self.player_id = data.get("player_id", self.player_id)
        self.training_history = data.get("training_history", [])

    @property
    def q_table_size(self) -> int:
        """Number of state-action pairs in Q-table."""
        return len(self.q_table)


class RandomAgent:
    """Baseline agent that selects actions uniformly at random."""

    def __init__(self, player_id: int = 2):
        self.player_id = player_id

    def choose_action(self, state: tuple, valid_actions: list, training: bool = True) -> int:
        if not valid_actions:
            return -1
        return random.choice(valid_actions)
