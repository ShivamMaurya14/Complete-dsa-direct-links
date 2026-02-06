# 🧠 Unbeatable Tic-Tac-Toe AI

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?style=for-the-badge&logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-success?style=for-the-badge)

A robust **Reinforcement Learning (Q-Learning)** implementation that masters the game of Tic-Tac-Toe through self-play. This agent learns optimal strategies from scratch without human intervention, eventually becoming impossible to defeat.

---

## 📋 Table of Contents

- [Overview](#-project-overview)
- [Key Features](#-key-features)
- [The First-Move Advantage](#-the-first-move-advantage)
- [Project Structure](#-project-structure)
- [Installation & Usage](#-installation--usage)
- [How It Works](#-how-it-works)
- [Contributing](#-contributing)
- [License](#-license)

---

## 📌 Project Overview

This project demonstrates the power of **Reinforcement Learning** in game theory. Starting with zero knowledge, the AI plays thousands of games against itself, exploring the state space and updating its policy based on game outcomes. 

By the end of training, the agent converges to a **Nash Equilibrium**, ensuring that it will **never lose** a game, regardless of the opponent's strategy (Proof of Concept).

## 🚀 Key Features

| Feature | Description |
|---------|-------------|
| **Self-Play Training** | The agent plays 50,000+ episodes against itself to learn every possible board state. |
| **Q-Learning Algorithm** | Implements value-based learning with a history-based update mechanism for stable convergence. |
| **Interactive Gameplay** | Features a polished Jupyter Notebook widget interface for real-time Human vs. AI matches. |
| **Smart Exploration** | Uses an Epsilon-Greedy strategy that decays over time, balancing exploration and exploitation. |

## ⚔️ The First-Play Advantage

In this implementation, the **AI is assigned the role of Player 'X'**, meaning it always makes the first move.

**Why does this matter?**
In Game Theory, Tic-Tac-Toe is a "solved" game. With optimal play from both sides, the game will always end in a **Draw**. However, the first player ('X') possesses the **First-Mover Advantage**:
- Controls the flow of the game.
- Is the only one with a theoretical possibility of winning if the opponent makes a sub-optimal move.
- The second player ('O') can *at best* hope for a draw against a perfect 'X'.

By giving the AI the first move, we allow it to dictate the pace and aggressively punish any mistakes made by the human player.

## 📂 Project Structure

```text
├── game.ipynb          # Main Jupyter Notebook (Training & Game Interface)
├── game_logic.py       # Core logic: Environment and Q-Learning Agent classes
├── test_game.py        # Unit tests for game logic and agent behavior
├── requirements.txt    # List of project dependencies
└── README.md           # Project documentation
```

## 🛠️ Installation & Usage

### Prerequisites
- Python 3.8 or higher
- Jupyter Notebook environment

### Steps

1. **Clone the repository**:
   ```bash
   git clone https://github.com/ShivamMaurya14/Unbeatable-Tic-Tac-Toe-RL.git
   cd Unbeatable-Tic-Tac-Toe-RL
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Game**:
   ```bash
   jupyter notebook game.ipynb
   ```
   *Open the notebook and run all cells to train the agent (takes ~30 seconds) and start the interactive interface.*

## 🤖 How It Works

The AI uses a **Q-Table** to store the value of every action in every state:

1. **State Representation**: The board is represented as a tuple (e.g., `('X', ' ', 'O', ...)`).
2. **Reward System**:
   - `+1.0` for Winning
   - `-1.0` for Losing
   - `0.5` for a Draw (Incentivizes blocking losses even if a win isn't possible)
3. **Decision Making**: During the "Thinking" phase, the AI looks up the current board state in its Q-Table and selects the move with the highest expected future reward.

## 🤝 Contributing

Contributions are welcome! Please follow these steps:
1. Fork the project.
2. Create your feature branch (`git checkout -b feature/AmazingFeature`).
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---
*Developed with ❤️ by Shivam Maurya*
