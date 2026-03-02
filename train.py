"""
Training script for the Q-Learning Tic-Tac-Toe agent.

Training strategy: Two Q-Learning agents play against each other (self-play).
After training, agent performance is evaluated against a random baseline.
Training curves are plotted showing win rate progression.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from game_env import TicTacToeEnv, REWARD_WIN, REWARD_LOSE, REWARD_DRAW
from q_agent import QLearningAgent, RandomAgent

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "q_table.pkl")

TRAIN_EPISODES = 200_000
EVAL_INTERVAL = 5_000
EVAL_GAMES = 500


def train_self_play(episodes: int = TRAIN_EPISODES, verbose: bool = True):
    """
    Train two Q-learning agents via self-play.
    Returns the trained agent for player 1.
    """
    env = TicTacToeEnv()
    agent1 = QLearningAgent(player_id=1, alpha=0.1, gamma=0.95,
                            epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.99997)
    agent2 = QLearningAgent(player_id=2, alpha=0.1, gamma=0.95,
                            epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.99997)

    stats = {"agent1_wins": 0, "agent2_wins": 0, "draws": 0}
    eval_history = []  # (episode, win_rate_vs_random)
    win_history = []   # rolling win rate during training

    for episode in range(1, episodes + 1):
        state = env.reset()
        trajectory1 = []  # (state, action) for agent1
        trajectory2 = []  # (state, action) for agent2

        while not env.done:
            valid = env.get_valid_actions()
            if env.current_player == 1:
                action = agent1.choose_action(state, valid, training=True)
                trajectory1.append((state, action, valid))
            else:
                action = agent2.choose_action(state, valid, training=True)
                trajectory2.append((state, action, valid))

            next_state, reward, done, info = env.step(action)

            if done:
                # Assign final rewards to both agents
                if info["result"] == "win":
                    winner = info["winner"]
                    if winner == 1:
                        stats["agent1_wins"] += 1
                        _update_trajectory(agent1, trajectory1, REWARD_WIN, next_state, [], True)
                        _update_trajectory(agent2, trajectory2, REWARD_LOSE, next_state, [], True)
                    else:
                        stats["agent2_wins"] += 1
                        _update_trajectory(agent1, trajectory1, REWARD_LOSE, next_state, [], True)
                        _update_trajectory(agent2, trajectory2, REWARD_WIN, next_state, [], True)
                elif info["result"] == "draw":
                    stats["draws"] += 1
                    _update_trajectory(agent1, trajectory1, REWARD_DRAW, next_state, [], True)
                    _update_trajectory(agent2, trajectory2, REWARD_DRAW, next_state, [], True)
            else:
                # Intermediate update for the acting agent
                next_valid = env.get_valid_actions()
                if info["acting_player"] == 1 and len(trajectory1) >= 2:
                    prev_s, prev_a, _ = trajectory1[-2]
                    agent1.update(prev_s, prev_a, 0.0, state, valid, False)
                elif info["acting_player"] == 2 and len(trajectory2) >= 2:
                    prev_s, prev_a, _ = trajectory2[-2]
                    agent2.update(prev_s, prev_a, 0.0, state, valid, False)

            state = next_state

        agent1.decay_epsilon()
        agent2.decay_epsilon()
        agent1.decay_alpha()
        agent2.decay_alpha()

        # Periodic evaluation against random agent
        if episode % EVAL_INTERVAL == 0:
            win_rate = evaluate_vs_random(agent1, EVAL_GAMES)
            eval_history.append((episode, win_rate))
            total = stats["agent1_wins"] + stats["agent2_wins"] + stats["draws"]
            if verbose:
                print(f"Episode {episode:>7d}/{episodes} | "
                      f"ε={agent1.epsilon:.4f} α={agent1.alpha:.4f} | "
                      f"Q-table: {agent1.q_table_size:,} entries | "
                      f"vs Random WR: {win_rate:.1%} | "
                      f"Self-play W/L/D: {stats['agent1_wins']}/{stats['agent2_wins']}/{stats['draws']}")

    # Share knowledge: merge agent2's Q-table into agent1 (for playing as O)
    for key, value in agent2.q_table.items():
        if key not in agent1.q_table or abs(agent1.q_table[key]) < abs(value):
            agent1.q_table[key] = value

    agent1.training_history = eval_history
    agent1.epsilon = 0.0
    return agent1, eval_history, stats


def _update_trajectory(agent, trajectory, final_reward, final_state, final_valid, done):
    """Backpropagate terminal reward through the trajectory."""
    if not trajectory:
        return
    # Update last step with final reward
    last_s, last_a, _ = trajectory[-1]
    agent.update(last_s, last_a, final_reward, final_state, final_valid, done)

    # Backpropagate discounted reward through earlier steps
    for i in range(len(trajectory) - 2, -1, -1):
        s, a, _ = trajectory[i]
        next_s, next_a, next_v = trajectory[i + 1]
        agent.update(s, a, 0.0, next_s, next_v, False)


def evaluate_vs_random(agent: QLearningAgent, num_games: int = 1000) -> float:
    """Evaluate agent win rate against a random opponent."""
    env = TicTacToeEnv()
    random_agent = RandomAgent(player_id=2)
    wins = 0

    for game in range(num_games):
        state = env.reset()
        # Alternate who goes first
        if game % 2 == 1:
            first_player = 2
            action = random_agent.choose_action(state, env.get_valid_actions())
            state, _, _, _ = env.step(action)

        while not env.done:
            valid = env.get_valid_actions()
            if env.current_player == 1:
                action = agent.choose_action(state, valid, training=False)
            else:
                action = random_agent.choose_action(state, valid)
            state, reward, done, info = env.step(action)

        if env.winner == 1:
            wins += 1

    return wins / num_games


def plot_training_curve(eval_history, save_path=None):
    """Plot and optionally save the training curve."""
    episodes, win_rates = zip(*eval_history)

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(episodes, [wr * 100 for wr in win_rates], "b-o", markersize=3, linewidth=1.5)
    ax.set_xlabel("Training Episodes", fontsize=12)
    ax.set_ylabel("Win Rate vs Random Agent (%)", fontsize=12)
    ax.set_title("Q-Learning Training Progress", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=50, color="r", linestyle="--", alpha=0.5, label="50% baseline")
    ax.legend(fontsize=11)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Training curve saved to {save_path}")
    plt.close(fig)


def main():
    print("=" * 60)
    print("  Q-Learning Tic-Tac-Toe Training")
    print("=" * 60)
    print(f"  Episodes: {TRAIN_EPISODES:,}")
    print(f"  Eval interval: every {EVAL_INTERVAL:,} episodes")
    print(f"  Eval games per check: {EVAL_GAMES}")
    print("=" * 60)

    agent, eval_history, stats = train_self_play(TRAIN_EPISODES)

    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("=" * 60)
    print(f"  Q-table size: {agent.q_table_size:,} state-action pairs")
    print(f"  Final win rate vs random: {eval_history[-1][1]:.1%}")

    # Final thorough evaluation
    final_wr = evaluate_vs_random(agent, 2000)
    print(f"  Final evaluation (2000 games): {final_wr:.1%}")

    agent.save(MODEL_PATH)
    print(f"  Model saved to: {MODEL_PATH}")

    plot_path = os.path.join(MODEL_DIR, "training_curve.png")
    plot_training_curve(eval_history, save_path=plot_path)


if __name__ == "__main__":
    main()
