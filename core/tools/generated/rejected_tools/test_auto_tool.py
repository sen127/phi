import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import unittest
from auto_tool import run_auto_tool

class TestTool(unittest.TestCase):
    def test_run(self):
        # Call the function and assert it returns a dict
        res = run_auto_tool(100, 100, 1, 0.05, 0.2)
        self.assertIsInstance(res, dict)

if __name__ == '__main__':
    unittest.main()