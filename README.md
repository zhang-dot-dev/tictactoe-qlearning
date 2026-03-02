# Tic-Tac-Toe with Q-Learning AI

A Tic-Tac-Toe (井字棋) game powered by Q-Learning reinforcement learning algorithm. The AI agent learns optimal strategies through self-play training and can compete against human players.

## Project Structure

```
chess-play/
├── main.py           # Application entry point
├── game_env.py       # Game environment (state, actions, rewards)
├── q_agent.py        # Q-Learning agent implementation
├── train.py          # Training script with visualization
├── gui.py            # Tkinter-based graphical user interface
├── report.md         # Assignment report (1000-1500 words)
├── requirements.txt  # Python dependencies
├── README.md         # This file
└── models/
    └── q_table.pkl   # Pre-trained Q-table (generated after training)
```

## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the AI Agent

```bash
python train.py
```

This will train the Q-Learning agent through 200,000 episodes of self-play and save the Q-table to `models/q_table.pkl`. A training curve will be displayed showing the agent's learning progress.

### 3. Play the Game

```bash
python main.py
```

This launches the GUI where you can:
- **Human vs AI**: Play against the trained Q-Learning agent
- **AI vs AI**: Watch two AI agents compete
- View real-time Q-values for each board position
- Track win/loss/draw statistics

## Game Rules

- Two players take turns placing their marks (X and O) on a 3×3 grid
- The player who first gets 3 marks in a row (horizontal, vertical, or diagonal) wins
- If all 9 cells are filled without a winner, the game is a draw

## Q-Learning Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Learning Rate (α) | 0.1 → 0.01 | Decays over training |
| Discount Factor (γ) | 0.95 | Future reward weight |
| Epsilon (ε) | 1.0 → 0.01 | Exploration rate decay |
| Episodes | 200,000 | Self-play training games |

## Technologies

- **Python 3.8+**
- **Tkinter** - GUI framework
- **NumPy** - Numerical operations
- **Matplotlib** - Training visualization
