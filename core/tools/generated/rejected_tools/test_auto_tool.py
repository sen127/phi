import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import unittest
from auto_tool import run_auto_tool

class TestTool(unittest.TestCase):
    def test_run(self):
        res = run_auto_tool(revenue=1000, growth_rate=0.05, margin=0.20, di
discount_rate=0.10, years=3)
        self.assertIsInstance(res, dict)

if __name__ == '__main__':
    unittest.main()