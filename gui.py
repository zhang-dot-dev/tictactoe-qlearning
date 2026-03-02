"""
Tkinter GUI for Tic-Tac-Toe with Q-Learning AI.

Features:
  - Human vs AI and AI vs AI game modes
  - Real-time Q-value visualization on the board
  - Win/Loss/Draw statistics tracking
  - Training status and agent information display
"""

import tkinter as tk
from tkinter import messagebox, font as tkfont
import os
import time
from game_env import TicTacToeEnv
from q_agent import QLearningAgent, RandomAgent

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "q_table.pkl")

# Color palette
COLOR_BG = "#1a1a2e"
COLOR_BOARD = "#16213e"
COLOR_LINE = "#0f3460"
COLOR_X = "#e94560"
COLOR_O = "#00d2ff"
COLOR_EMPTY = "#233554"
COLOR_HOVER = "#2a4a7f"
COLOR_TEXT = "#eaeaea"
COLOR_ACCENT = "#e94560"
COLOR_WIN_HIGHLIGHT = "#ffd700"
COLOR_QVAL_POS = "#4ecca3"
COLOR_QVAL_NEG = "#e94560"
COLOR_BUTTON = "#0f3460"
COLOR_BUTTON_HOVER = "#1a5276"


class TicTacToeGUI:
    """Main GUI application for the Tic-Tac-Toe game."""

    CELL_SIZE = 140
    BOARD_PADDING = 30
    INFO_WIDTH = 320

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Tic-Tac-Toe — Q-Learning AI")
        self.root.configure(bg=COLOR_BG)
        self.root.resizable(False, False)

        self.env = TicTacToeEnv()
        self.ai_agent = QLearningAgent(player_id=2)
        self.model_loaded = False
        self.show_q_values = True
        self.game_mode = "human_vs_ai"  # or "ai_vs_ai"
        self.human_player = 1
        self.stats = {"wins": 0, "losses": 0, "draws": 0}
        self.game_active = True
        self.winning_cells = []

        self._load_model()
        self._setup_fonts()
        self._build_ui()
        self._draw_board()

    def _load_model(self):
        """Try to load the pre-trained Q-table."""
        if os.path.exists(MODEL_PATH):
            try:
                self.ai_agent.load(MODEL_PATH)
                self.ai_agent.epsilon = 0.0
                self.model_loaded = True
            except Exception as e:
                print(f"Warning: Could not load model: {e}")
                self.model_loaded = False

    def _setup_fonts(self):
        self.font_title = tkfont.Font(family="Helvetica", size=22, weight="bold")
        self.font_subtitle = tkfont.Font(family="Helvetica", size=12)
        self.font_cell = tkfont.Font(family="Helvetica", size=48, weight="bold")
        self.font_qval = tkfont.Font(family="Helvetica", size=10)
        self.font_stat_label = tkfont.Font(family="Helvetica", size=11)
        self.font_stat_value = tkfont.Font(family="Helvetica", size=18, weight="bold")
        self.font_button = tkfont.Font(family="Helvetica", size=12, weight="bold")
        self.font_info = tkfont.Font(family="Helvetica", size=10)

    def _build_ui(self):
        """Build the complete UI layout."""
        total_w = self.CELL_SIZE * 3 + self.BOARD_PADDING * 2 + self.INFO_WIDTH + 40
        total_h = self.CELL_SIZE * 3 + self.BOARD_PADDING * 2 + 80
        self.root.geometry(f"{total_w}x{total_h}")

        # Main container
        main_frame = tk.Frame(self.root, bg=COLOR_BG)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Left: Game board
        board_w = self.CELL_SIZE * 3 + self.BOARD_PADDING * 2
        board_h = self.CELL_SIZE * 3 + self.BOARD_PADDING * 2
        self.canvas = tk.Canvas(
            main_frame, width=board_w, height=board_h,
            bg=COLOR_BOARD, highlightthickness=0
        )
        self.canvas.pack(side=tk.LEFT, padx=(0, 15))
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Motion>", self._on_hover)

        # Right: Info panel
        info_frame = tk.Frame(main_frame, bg=COLOR_BG, width=self.INFO_WIDTH)
        info_frame.pack(side=tk.RIGHT, fill=tk.Y, expand=False)
        info_frame.pack_propagate(False)

        # Title
        tk.Label(info_frame, text="Tic-Tac-Toe", font=self.font_title,
                 bg=COLOR_BG, fg=COLOR_TEXT).pack(pady=(5, 0))
        tk.Label(info_frame, text="Q-Learning AI", font=self.font_subtitle,
                 bg=COLOR_BG, fg=COLOR_O).pack(pady=(0, 15))

        # Status label
        self.status_var = tk.StringVar(value="Your turn (X)")
        tk.Label(info_frame, textvariable=self.status_var, font=self.font_subtitle,
                 bg=COLOR_BG, fg=COLOR_ACCENT).pack(pady=(0, 10))

        # Statistics frame
        stats_frame = tk.Frame(info_frame, bg=COLOR_LINE, relief=tk.FLAT)
        stats_frame.pack(fill=tk.X, padx=10, pady=5)

        for col, (label, key, color) in enumerate([
            ("Wins", "wins", COLOR_QVAL_POS),
            ("Losses", "losses", COLOR_ACCENT),
            ("Draws", "draws", COLOR_TEXT),
        ]):
            f = tk.Frame(stats_frame, bg=COLOR_LINE)
            f.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=8, pady=8)
            tk.Label(f, text=label, font=self.font_stat_label,
                     bg=COLOR_LINE, fg=COLOR_TEXT).pack()
            lbl = tk.Label(f, text="0", font=self.font_stat_value,
                           bg=COLOR_LINE, fg=color)
            lbl.pack()
            setattr(self, f"stat_{key}_label", lbl)

        # Separator
        tk.Frame(info_frame, bg=COLOR_LINE, height=2).pack(fill=tk.X, padx=10, pady=10)

        # Game mode selection
        mode_frame = tk.Frame(info_frame, bg=COLOR_BG)
        mode_frame.pack(fill=tk.X, padx=10, pady=5)
        tk.Label(mode_frame, text="Game Mode", font=self.font_stat_label,
                 bg=COLOR_BG, fg=COLOR_TEXT).pack(anchor=tk.W)

        self.mode_var = tk.StringVar(value="human_vs_ai")
        for text, val in [("Human vs AI", "human_vs_ai"), ("AI vs AI", "ai_vs_ai")]:
            rb = tk.Radiobutton(
                mode_frame, text=text, variable=self.mode_var, value=val,
                font=self.font_info, bg=COLOR_BG, fg=COLOR_TEXT,
                selectcolor=COLOR_LINE, activebackground=COLOR_BG,
                activeforeground=COLOR_O, command=self._on_mode_change
            )
            rb.pack(anchor=tk.W, padx=10)

        # Q-value toggle
        self.qval_var = tk.BooleanVar(value=True)
        cb = tk.Checkbutton(
            info_frame, text="Show Q-values", variable=self.qval_var,
            font=self.font_info, bg=COLOR_BG, fg=COLOR_TEXT,
            selectcolor=COLOR_LINE, activebackground=COLOR_BG,
            activeforeground=COLOR_O, command=self._draw_board
        )
        cb.pack(padx=10, pady=5, anchor=tk.W)

        # Buttons
        btn_frame = tk.Frame(info_frame, bg=COLOR_BG)
        btn_frame.pack(fill=tk.X, padx=10, pady=10)

        self.new_game_btn = self._make_button(btn_frame, "New Game", self._new_game)
        self.new_game_btn.pack(fill=tk.X, pady=3)

        self.reset_stats_btn = self._make_button(btn_frame, "Reset Stats", self._reset_stats)
        self.reset_stats_btn.pack(fill=tk.X, pady=3)

        # Model info
        tk.Frame(info_frame, bg=COLOR_LINE, height=2).pack(fill=tk.X, padx=10, pady=10)
        model_status = "Loaded ✓" if self.model_loaded else "Not found ✗"
        model_color = COLOR_QVAL_POS if self.model_loaded else COLOR_ACCENT
        tk.Label(info_frame, text=f"AI Model: {model_status}", font=self.font_info,
                 bg=COLOR_BG, fg=model_color).pack(padx=10, anchor=tk.W)

        if self.model_loaded:
            tk.Label(info_frame, text=f"Q-table: {self.ai_agent.q_table_size:,} entries",
                     font=self.font_info, bg=COLOR_BG, fg=COLOR_TEXT).pack(padx=10, anchor=tk.W)

        # Current reward display
        self.reward_var = tk.StringVar(value="Reward: —")
        tk.Label(info_frame, textvariable=self.reward_var, font=self.font_info,
                 bg=COLOR_BG, fg=COLOR_O).pack(padx=10, pady=(10, 0), anchor=tk.W)

    def _make_button(self, parent, text, command):
        """Create a styled button."""
        btn = tk.Button(
            parent, text=text, command=command,
            font=self.font_button, bg=COLOR_BUTTON, fg=COLOR_TEXT,
            activebackground=COLOR_BUTTON_HOVER, activeforeground=COLOR_TEXT,
            relief=tk.FLAT, cursor="hand2", padx=15, pady=6
        )
        btn.bind("<Enter>", lambda e: btn.config(bg=COLOR_BUTTON_HOVER))
        btn.bind("<Leave>", lambda e: btn.config(bg=COLOR_BUTTON))
        return btn

    def _cell_coords(self, index):
        """Convert cell index (0-8) to canvas coordinates (x1, y1, x2, y2)."""
        row, col = divmod(index, 3)
        x1 = self.BOARD_PADDING + col * self.CELL_SIZE
        y1 = self.BOARD_PADDING + row * self.CELL_SIZE
        x2 = x1 + self.CELL_SIZE
        y2 = y1 + self.CELL_SIZE
        return x1, y1, x2, y2

    def _cell_center(self, index):
        """Get center coordinates of a cell."""
        x1, y1, x2, y2 = self._cell_coords(index)
        return (x1 + x2) / 2, (y1 + y2) / 2

    def _pixel_to_cell(self, px, py) -> int:
        """Convert pixel coordinates to cell index, or -1 if outside."""
        col = (px - self.BOARD_PADDING) // self.CELL_SIZE
        row = (py - self.BOARD_PADDING) // self.CELL_SIZE
        if 0 <= row < 3 and 0 <= col < 3:
            return int(row * 3 + col)
        return -1

    def _draw_board(self):
        """Redraw the entire board."""
        self.canvas.delete("all")
        state = self.env.get_state()
        valid_actions = self.env.get_valid_actions() if not self.env.done else []

        # Draw cells
        for i in range(9):
            x1, y1, x2, y2 = self._cell_coords(i)
            fill = COLOR_WIN_HIGHLIGHT if i in self.winning_cells else COLOR_EMPTY
            self.canvas.create_rectangle(x1 + 2, y1 + 2, x2 - 2, y2 - 2,
                                         fill=fill, outline=COLOR_LINE, width=2)

        # Draw X's and O's
        for i in range(9):
            cx, cy = self._cell_center(i)
            if state[i] == 1:
                self._draw_x(cx, cy)
            elif state[i] == 2:
                self._draw_o(cx, cy)

        # Draw Q-values for empty cells
        if self.qval_var.get() and self.model_loaded and not self.env.done:
            q_vals = self.ai_agent.get_q_values_for_state(state, valid_actions)
            if q_vals:
                max_q = max(abs(v) for v in q_vals.values()) if q_vals else 1
                max_q = max(max_q, 0.01)

                for action, qv in q_vals.items():
                    cx, cy = self._cell_center(action)
                    color = COLOR_QVAL_POS if qv >= 0 else COLOR_QVAL_NEG
                    self.canvas.create_text(
                        cx, cy + 45, text=f"Q={qv:.3f}",
                        font=self.font_qval, fill=color
                    )

    def _draw_x(self, cx, cy):
        """Draw an X mark centered at (cx, cy)."""
        size = 35
        self.canvas.create_line(cx - size, cy - size, cx + size, cy + size,
                                fill=COLOR_X, width=5, capstyle=tk.ROUND)
        self.canvas.create_line(cx + size, cy - size, cx - size, cy + size,
                                fill=COLOR_X, width=5, capstyle=tk.ROUND)

    def _draw_o(self, cx, cy):
        """Draw an O mark centered at (cx, cy)."""
        size = 35
        self.canvas.create_oval(cx - size, cy - size, cx + size, cy + size,
                                outline=COLOR_O, width=5)

    def _on_hover(self, event):
        """Highlight cell on hover when it's human's turn."""
        if not self.game_active or self.env.done:
            return
        if self.game_mode == "ai_vs_ai":
            return
        if self.env.current_player != self.human_player:
            return

        cell = self._pixel_to_cell(event.x, event.y)
        self._draw_board()
        if cell >= 0 and self.env.board[cell] == 0:
            x1, y1, x2, y2 = self._cell_coords(cell)
            self.canvas.create_rectangle(x1 + 2, y1 + 2, x2 - 2, y2 - 2,
                                         fill=COLOR_HOVER, outline=COLOR_LINE, width=2)
            # Show faded X
            cx, cy = self._cell_center(cell)
            size = 35
            self.canvas.create_line(cx - size, cy - size, cx + size, cy + size,
                                    fill=COLOR_X, width=3, capstyle=tk.ROUND,
                                    stipple="gray50")
            self.canvas.create_line(cx + size, cy - size, cx - size, cy + size,
                                    fill=COLOR_X, width=3, capstyle=tk.ROUND,
                                    stipple="gray50")

    def _on_click(self, event):
        """Handle human player's click."""
        if not self.game_active or self.env.done:
            return
        if self.game_mode == "ai_vs_ai":
            return
        if self.env.current_player != self.human_player:
            return

        cell = self._pixel_to_cell(event.x, event.y)
        if cell < 0 or self.env.board[cell] != 0:
            return

        # Human move
        state, reward, done, info = self.env.step(cell)
        self._draw_board()

        if done:
            self._handle_game_over(info)
            return

        # AI move
        self.status_var.set("AI is thinking...")
        self.root.update()
        self.root.after(300, self._ai_move)

    def _ai_move(self):
        """Execute AI agent's move."""
        if self.env.done:
            return

        state = self.env.get_state()
        valid = self.env.get_valid_actions()

        if not valid:
            return

        action = self.ai_agent.choose_action(state, valid, training=False)
        q_vals = self.ai_agent.get_q_values_for_state(state, valid)
        chosen_q = q_vals.get(action, 0)
        self.reward_var.set(f"AI chose cell {action} (Q={chosen_q:.3f})")

        next_state, reward, done, info = self.env.step(action)
        self._draw_board()

        if done:
            self._handle_game_over(info)
        else:
            self.status_var.set("Your turn (X)")

    def _handle_game_over(self, info):
        """Process end of game."""
        self.game_active = False

        # Find winning cells
        if info["result"] == "win":
            from game_env import WINNING_COMBINATIONS
            for combo in WINNING_COMBINATIONS:
                vals = [self.env.board[i] for i in combo]
                if vals[0] != 0 and vals[0] == vals[1] == vals[2]:
                    self.winning_cells = list(combo)
                    break

        self._draw_board()

        if info["result"] == "win":
            winner = info["winner"]
            if winner == self.human_player:
                self.stats["wins"] += 1
                self.status_var.set("🎉 You Win!")
                self.reward_var.set("Reward: +1.0 (Win)")
            else:
                self.stats["losses"] += 1
                self.status_var.set("AI Wins!")
                self.reward_var.set("Reward: -1.0 (Lose)")
        elif info["result"] == "draw":
            self.stats["draws"] += 1
            self.status_var.set("Draw!")
            self.reward_var.set("Reward: +0.3 (Draw)")

        self._update_stats_display()

    def _run_ai_vs_ai(self):
        """Run one step of AI vs AI game."""
        if self.env.done or self.game_mode != "ai_vs_ai":
            return

        state = self.env.get_state()
        valid = self.env.get_valid_actions()

        if self.env.current_player == 1:
            action = self.ai_agent.choose_action(state, valid, training=False)
            player_name = "AI-X"
        else:
            action = self.ai_agent.choose_action(state, valid, training=False)
            player_name = "AI-O"

        q_vals = self.ai_agent.get_q_values_for_state(state, valid)
        chosen_q = q_vals.get(action, 0)
        self.reward_var.set(f"{player_name} → cell {action} (Q={chosen_q:.3f})")

        next_state, reward, done, info = self.env.step(action)
        self._draw_board()

        if done:
            self.game_active = False
            if info["result"] == "win":
                from game_env import WINNING_COMBINATIONS
                for combo in WINNING_COMBINATIONS:
                    vals = [self.env.board[i] for i in combo]
                    if vals[0] != 0 and vals[0] == vals[1] == vals[2]:
                        self.winning_cells = list(combo)
                        break
                self._draw_board()
                self.status_var.set(f"Player {info['winner']} ({'X' if info['winner']==1 else 'O'}) Wins!")
            else:
                self.status_var.set("Draw!")
        else:
            next_player = "X" if self.env.current_player == 1 else "O"
            self.status_var.set(f"AI ({next_player}) thinking...")
            self.root.after(500, self._run_ai_vs_ai)

    def _new_game(self):
        """Start a new game."""
        self.env.reset()
        self.game_active = True
        self.winning_cells = []
        self.reward_var.set("Reward: —")

        if self.game_mode == "human_vs_ai":
            self.status_var.set("Your turn (X)")
        else:
            self.status_var.set("AI vs AI — Watch!")
            self.root.after(500, self._run_ai_vs_ai)

        self._draw_board()

    def _reset_stats(self):
        """Reset win/loss/draw counters."""
        self.stats = {"wins": 0, "losses": 0, "draws": 0}
        self._update_stats_display()

    def _update_stats_display(self):
        """Update statistics labels."""
        self.stat_wins_label.config(text=str(self.stats["wins"]))
        self.stat_losses_label.config(text=str(self.stats["losses"]))
        self.stat_draws_label.config(text=str(self.stats["draws"]))

    def _on_mode_change(self):
        """Handle game mode radio button change."""
        self.game_mode = self.mode_var.get()
        self._new_game()
