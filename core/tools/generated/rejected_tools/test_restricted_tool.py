import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import unittest
from restricted_tool import run_restricted_tool

class TestTool(unittest.TestCase):
    def test_run(self):
        res = run_restricted_tool(100, 105, 1, 0.05, 0.2)
        self.assertIsInstance(res, dict)

if __name__ == '__main__':
    unittest.main()