"""Contract tests for the synthetic inputs used by the dashboard."""
from pathlib import Path
import unittest

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw"


class SyntheticDataContractTests(unittest.TestCase):
    def test_customer_calls_contract(self):
        path = RAW_DATA / "synthetic_customer_calls.csv"
        self.assertTrue(path.exists())
        data = pd.read_csv(path)
        required = {"customer_id", "customer_name", "call_reason_text", "billing_status", "previous_call_count"}
        self.assertTrue(required.issubset(data.columns))
        self.assertGreater(len(data), 0)

    def test_manager_predictive_contract(self):
        path = RAW_DATA / "manager_predictive_data.csv"
        self.assertTrue(path.exists())
        data = pd.read_csv(path)
        required = {
            "interaction_id",
            "interaction_date",
            "risk_score",
            "handle_time_minutes",
            "estimated_cost_per_contact",
            "churn_risk_score",
        }
        self.assertTrue(required.issubset(data.columns))
        self.assertGreater(len(data), 0)
        dates = pd.to_datetime(data["interaction_date"], errors="coerce")
        self.assertFalse(dates.isna().any())
        self.assertTrue((data["handle_time_minutes"] >= 0).all())
        self.assertTrue((data["estimated_cost_per_contact"] >= 0).all())


if __name__ == "__main__":
    unittest.main()