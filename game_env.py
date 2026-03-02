"""
Tic-Tac-Toe Game Environment for Reinforcement Learning.

State representation: tuple of 9 integers
  0 = empty, 1 = player X, 2 = player O

Action space: integers 0-8 representing board positions
  0 | 1 | 2
  ---------
  3 | 4 | 5
  ---------
  6 | 7 | 8

Reward scheme:
  Win:   +1.0
  Lose:  -1.0
  Draw:  +0.3
  Invalid move: -5.0 (heavily penalized)
"""

import numpy as np
from typing import Optional

WINNING_COMBINATIONS = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # columns
    (0, 4, 8), (2, 4, 6),              # diagonals
]

REWARD_WIN = 1.0
REWARD_LOSE = -1.0
REWARD_DRAW = 0.3
REWARD_INVALID = -5.0
REWARD_STEP = 0.0


class TicTacToeEnv:
    """Tic-Tac-Toe environment following RL conventions."""

    def __init__(self):
        self.board = None
        self.current_player = None
        self.done = None
        self.winner = None
        self.reset()

    def reset(self) -> tuple:
        """Reset the board and return initial state."""
        self.board = np.zeros(9, dtype=int)
        self.current_player = 1  # Player 1 (X) goes first
        self.done = False
        self.winner = None
        return self.get_state()

    def get_state(self) -> tuple:
        """Return the current board state as a hashable tuple."""
        return tuple(self.board.tolist())

    def get_valid_actions(self) -> list:
        """Return list of valid action indices (empty cells)."""
        return [i for i in range(9) if self.board[i] == 0]

    def check_winner(self) -> Optional[int]:
        """Check if there is a winner. Returns player number or None."""
        for combo in WINNING_COMBINATIONS:
            vals = [self.board[i] for i in combo]
            if vals[0] != 0 and vals[0] == vals[1] == vals[2]:
                return vals[0]
        return None

    def is_draw(self) -> bool:
        """Check if the game is a draw (all cells filled, no winner)."""
        return len(self.get_valid_actions()) == 0 and self.check_winner() is None

    def step(self, action: int) -> tuple:
        """
        Execute one step in the environment.

        Args:
            action: Board position (0-8) to place mark.

        Returns:
            (next_state, reward, done, info) tuple.
        """
        if self.done:
            return self.get_state(), 0.0, True, {"error": "game_over"}

        if action < 0 or action > 8 or self.board[action] != 0:
            return self.get_state(), REWARD_INVALID, False, {"error": "invalid_move"}

        self.board[action] = self.current_player
        winner = self.check_winner()

        if winner is not None:
            self.done = True
            self.winner = winner
            reward = REWARD_WIN
            info = {"result": "win", "winner": winner}
        elif self.is_draw():
            self.done = True
            self.winner = 0
            reward = REWARD_DRAW
            info = {"result": "draw"}
        else:
            reward = REWARD_STEP
            info = {"result": "continue"}

        acting_player = self.current_player
        self.current_player = 3 - self.current_player  # switch: 1->2, 2->1

        info["acting_player"] = acting_player
        return self.get_state(), reward, self.done, info

    def render(self) -> str:
        """Return a string representation of the board."""
        symbols = {0: ".", 1: "X", 2: "O"}
        lines = []
        for row in range(3):
            cells = [symbols[self.board[row * 3 + col]] for col in range(3)]
            lines.append(" | ".join(cells))
        return "\n-----------\n".join(lines)

    def clone(self) -> "TicTacToeEnv":
        """Return a deep copy of the environment."""
        env = TicTacToeEnv()
        env.board = self.board.copy()
        env.current_player = self.current_player
        env.done = self.done
        env.winner = self.winner
        return env
