"""
Main entry point for the Tic-Tac-Toe Q-Learning game.

Usage:
    python main.py          Launch the game GUI
    python main.py --train  Train the AI agent first, then launch GUI
"""

import sys
import os
import tkinter as tk


def main():
    if "--train" in sys.argv:
        print("Starting training...")
        from train import main as train_main
        train_main()
        print("\nTraining complete. Launching game...\n")

    model_path = os.path.join(os.path.dirname(__file__), "models", "q_table.pkl")
    if not os.path.exists(model_path):
        print("No trained model found. Training the AI agent first...")
        print("This will take about 1-2 minutes.\n")
        from train import main as train_main
        train_main()
        print("\nTraining complete. Launching game...\n")

    print("=" * 50)
    print("  Tic-Tac-Toe with Q-Learning AI")
    print("=" * 50)
    print("  Loading model and launching GUI...")
    print("  (If the window doesn't appear, check your taskbar)")
    print("=" * 50)

    from gui import TicTacToeGUI
    root = tk.Tk()
    app = TicTacToeGUI(root)

    print("  Game window opened. Enjoy playing!")
    print("  Close the window to exit.\n")

    root.mainloop()
    print("Game closed. Goodbye!")


if __name__ == "__main__":
    main()
