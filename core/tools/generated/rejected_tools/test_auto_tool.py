import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import unittest
from auto_tool import run_auto_tool

class TestTool(unittest.TestCase):
    def test_run(self):
        res = run_auto_tool(1.5, 2.0)
        self.assertIsInstance(res, dict)

if __name__ == '__main__':
    unittest.main()