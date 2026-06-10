import unittest
import sys
import os

# Add tools directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from trusted.dcf import run_dcf

class TestDCFTool(unittest.TestCase):
    def setUp(self):
        self.inputs = {
            "starting_revenue": 1000,
            "growth_rates": [0.08, 0.07, 0.06, 0.05, 0.04],
            "ebit_margin": 0.22,
            "tax_rate": 0.25,
            "depreciation_pct_revenue": 0.04,
            "capex_pct_revenue": 0.06,
            "nwc_pct_revenue": 0.02,
            "wacc": 0.10,
            "terminal_growth": 0.03
        }

    def test_dcf_basic_outputs(self):
        result = run_dcf(**self.inputs)
        
        # Output has 5 forecast years
        self.assertEqual(len(result["years"]), 5)
        
        # Revenue grows correctly
        # Year 1 revenue = 1000 * 1.08 = 1080
        self.assertAlmostEqual(result["years"][0]["revenue"], 1080.0, places=1)
        # Year 2 revenue = 1080 * 1.07 = 1155.6
        self.assertAlmostEqual(result["years"][1]["revenue"], 1155.6, places=1)

        # FCF equals NOPAT + D&A - capex - change in NWC
        yr1 = result["years"][0]
        expected_fcf = yr1["nopat"] + yr1["depreciation"] - yr1["capex"] - yr1["change_nwc"]
        self.assertAlmostEqual(yr1["free_cash_flow"], expected_fcf, places=1)
        
        # Discount factors decline over time
        for i in range(1, 5):
            self.assertLess(result["years"][i]["discount_factor"], result["years"][i-1]["discount_factor"])

        # Enterprise value equals sum(PV FCF) + PV terminal value
        self.assertAlmostEqual(result["enterprise_value"], result["sum_pv_fcf"] + result["pv_terminal_value"], places=1)

    def test_wacc_validation(self):
        bad_inputs = self.inputs.copy()
        bad_inputs["wacc"] = 0.02
        bad_inputs["terminal_growth"] = 0.03
        # wacc <= terminal_growth raises error
        with self.assertRaises(ValueError):
            run_dcf(**bad_inputs)

if __name__ == '__main__':
    unittest.main()
