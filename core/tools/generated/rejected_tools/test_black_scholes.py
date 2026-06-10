import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import unittest
import sys
import os
# Ensure import works
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from black_scholes import run_black_scholes
except ImportError:
    # try direct import if filename differs
    pass

class TestGeneratedTool(unittest.TestCase):
    def test_logic(self):
        result = run_black_scholes(S=100, K=100, T=1, r=0.05, sigma=0.2, op
option_type='call')
        self.assertIsNotNone(result)
        self.assertIn('price', result)

if __name__ == '__main__':
    unittest.main()