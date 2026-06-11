import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import unittest
from restricted_tool import run_restricted_tool

class TestTool(unittest.TestCase):
    def test_run(self):
        # Call the function and assert it returns a dict
        res = run_restricted_tool(True, 10) # Example args: mirror_shattere
mirror_shattered=True, number_of_people_nearby=10
        self.assertIsInstance(res, dict)

if __name__ == '__main__':
    unittest.main()