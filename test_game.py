
import unittest
import os
import pickle
from game_logic import TicTacToeEnv, QAgent

class TestTicTacToe(unittest.TestCase):
    def setUp(self):
        self.env = TicTacToeEnv()
        self.agent = QAgent('X')

    def test_env_initialization(self):
        self.assertEqual(self.env.board, [' '] * 9)
        self.assertIsNone(self.env.winner)
        self.assertEqual(self.env.current_turn, 'X')

    def test_valid_move(self):
        self.assertTrue(self.env.make_move(0))
        self.assertEqual(self.env.board[0], 'X')
        self.assertEqual(self.env.current_turn, 'O')

    def test_invalid_move(self):
        self.env.make_move(0)
        self.assertFalse(self.env.make_move(0)) # Spot taken
        
    def test_win_condition_row(self):
        # X X X
        moves = [0, 3, 1, 4, 2] # X(0), O(3), X(1), O(4), X(2) -> Win
        for m in moves:
            self.env.make_move(m)
        self.assertEqual(self.env.winner, 'X')
        self.assertTrue(self.env.is_game_over())

    def test_agent_learning_simple(self):
        # Verify Q-values update
        initial_q = self.agent.get_q(self.env.get_state(), 0)
        self.assertEqual(initial_q, 0.0)
        
        # Fake update
        self.agent.update_q(self.env.get_state(), 0, 1.0, None, [])
        new_q = self.agent.get_q(self.env.get_state(), 0)
        self.assertGreater(new_q, 0.0)

    def test_save_load(self):
        self.agent.q_table[('test', 1)] = 0.5
        self.agent.save('test_model.pkl')
        
        new_agent = QAgent('X')
        new_agent.load('test_model.pkl')
        self.assertEqual(new_agent.q_table[('test', 1)], 0.5)
        
        os.remove('test_model.pkl')

if __name__ == '__main__':
    unittest.main()
