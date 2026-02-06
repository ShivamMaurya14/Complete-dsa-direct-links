
import random
import pickle
import numpy as np

class TicTacToeEnv:
    """
    A Tic-Tac-Toe Environment for Reinforcement Learning.
    
    Attributes:
        board (list): A list representing the 3x3 board (indices 0-8).
        winner (str | None): The winner ('X' or 'O') or None if game is ongoing/draw.
        current_turn (str): The player whose turn it is ('X' or 'O').
    """
    def __init__(self):
        self.reset()

    def reset(self):
        """Resets the game state."""
        self.board = [' ' for _ in range(9)]
        self.winner = None
        self.current_turn = 'X'
        return tuple(self.board)

    def available_actions(self):
        """Returns a list of available moves (indices 0-8)."""
        return [i for i, x in enumerate(self.board) if x == ' ']

    def make_move(self, action):
        """
        Executes a move for the current player.
        
        Args:
            action (int): The board index (0-8) to place the mark.
            
        Returns:
            bool: True if move was valid and executed, False otherwise.
        """
        if self.board[action] != ' ' or self.winner:
            return False
        
        self.board[action] = self.current_turn
        if self.check_winner(self.current_turn):
            self.winner = self.current_turn
        
        # Switch turn
        self.current_turn = 'O' if self.current_turn == 'X' else 'X'
        return True

    def check_winner(self, player):
        """Checks if the specified player has won."""
        win_conditions = [
            (0, 1, 2), (3, 4, 5), (6, 7, 8),
            (0, 3, 6), (1, 4, 7), (2, 5, 8),
            (0, 4, 8), (2, 4, 6)
        ]
        for a, b, c in win_conditions:
            if self.board[a] == self.board[b] == self.board[c] == player:
                return True
        return False

    def is_draw(self):
        """Checks if the game is a draw."""
        return ' ' not in self.board and self.winner is None

    def is_game_over(self):
        """Checks if the game has ended (win or draw)."""
        return self.winner is not None or self.is_draw()

    def get_state(self):
        """Returns the current board state as a tuple (hashable)."""
        return tuple(self.board)

class QAgent:
    """
    Q-Learning Agent for Tic-Tac-Toe.
    """
    def __init__(self, player, epsilon=0.1, alpha=0.5, gamma=0.9):
        self.player = player
        self.q_table = {} 
        self.epsilon = epsilon # Exploration rate
        self.alpha = alpha     # Learning rate
        self.gamma = gamma     # Discount factor

    def get_q(self, state, action):
        """Returns the Q-value for a given state-action pair."""
        return self.q_table.get((state, action), 0.0)

    def choose_action(self, state, available_actions, training=True):
        """
        Selects an action using Epsilon-Greedy strategy.
        
        Args:
            state (tuple): The current board state.
            available_actions (list): List of valid moves.
            training (bool): If True, uses epsilon exploration.
            
        Returns:
            int: The selected action.
        """
        if not available_actions:
            return None

        if training and random.random() < self.epsilon:
            return random.choice(available_actions)
        
        qs = [self.get_q(state, a) for a in available_actions]
        # If qs is empty or all are 0, max(qs) is 0.
        max_q = max(qs) if qs else 0
        
        # Pick randomly among the best actions to break ties
        best_actions = [a for a, q in zip(available_actions, qs) if q == max_q]
        return random.choice(best_actions) if best_actions else random.choice(available_actions)

    def update_q(self, state, action, reward, next_state, next_actions):
        """
        Updates the Q-table using the Q-Learning update rule.
        Note: For history-based Monte Carlo updates, next_state/next_actions can be ignored.
        """
        old_q = self.get_q(state, action)
        
        # Standard Q-Learning Component (off for MC-like updates usually, but kept for flexibility)
        if next_actions:
            max_next_q = max([self.get_q(next_state, a) for a in next_actions])
        else:
            max_next_q = 0 # Terminal state
        
        # Formula: Q(s,a) = Q(s,a) + alpha * (reward + gamma * maxQ(s',a') - Q(s,a))
        # For our Monte Carlo simplified update in TicTacToe, we treat 'reward' as the final outcome G
        # and gamma as effectively 1 (or absorbed) and max_next_q as 0 usually.
        # But to support both:
        
        if next_state is None: # Terminal update via Monte Carlo
             new_q = old_q + self.alpha * (reward - old_q)
        else:
             new_q = old_q + self.alpha * (reward + self.gamma * max_next_q - old_q)
             
        self.q_table[(state, action)] = new_q
    
    def save(self, filename):
        """Saves the Q-table to a file."""
        with open(filename, 'wb') as f:
            pickle.dump(self.q_table, f)
            
    def load(self, filename):
        """Loads the Q-table from a file."""
        try:
            with open(filename, 'rb') as f:
                self.q_table = pickle.load(f)
        except FileNotFoundError:
            print("No saved model found.")
