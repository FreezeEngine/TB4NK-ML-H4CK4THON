import tempfile
import unittest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.etl_benchmark import scan


class EtlBenchmarkTests(unittest.TestCase):
    def fixture(self, duplicate_offer=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "fixture.zip"
        with ZipFile(path, "w", ZIP_DEFLATED) as archive:
            archive.writestr("nested/categories.csv", "category_id;eligible\n1;1\n2;0\n")
            offer = "7;2025-01;1\n"
            archive.writestr("nested/offers_log.csv", "user_id;month;category_id\n" + offer * (1 + duplicate_offer))
            archive.writestr("nested/transactions.csv", "\n".join([
                "user_id;ts;category_id;amount_rub;cashback_rub;error",
                "7;2024-01-01 10:00;1;10.05;0;flagged",
                "7;2024-01-01 10:01;1;20.00;0;  ",
                "7;2025-01-01 10:00;1;-3.10;-1;",
                "7;2025-01-01 10:01;1;40.00;2;",
                "8;2025-01-01 10:02;2;7.00;0.7;flagged",
                "8;2025-01-01 10:03;1;0;0;",
                "7;2025-01-01 10:04;1;;;",
                "8;2025-02-29 10:00;9;8.00;1;",
                "8;2025-01-01 24:00;1;8.00;1;",
                "8;2025-01-01 10:04;9;8.00;1;",
            ]) + "\n")
        return path

    def test_chunk_equivalence_and_quality_overlap(self):
        path = self.fixture()
        small, large = scan(path, 2), scan(path, 30)
        self.assertEqual(small["sample"]["chunks"], 5)
        self.assertEqual(large["sample"]["chunks"], 1)
        self.assertEqual(small["result"], large["result"])
        result = small["result"]
        self.assertEqual(result["month_category_groups"], 3)
        self.assertEqual(result["quality"], {
            "source_rows": 10, "timestamp_in_window_rows": 8, "known_category_rows": 8,
            "aggregate_input_rows": 7, "invalid_timestamp_and_unknown_category_rows": 1,
            "eligible_aggregate_input_rows": 6,
        })
        self.assertEqual(result["totals"], {
            "rows": 7, "positive_rows": 4, "refund_rows": 1, "zero_rows": 1,
            "amount_missing": 1, "cashback_missing": 1, "flagged_rows": 2,
            "flagged_positive_rows": 2, "clean_positive_rows": 2,
            "positive_cents": 7705, "clean_positive_cents": 6000, "refund_cents": 310,
            "cashback_cents": 170, "net_cents": 7395, "nonzero_cashback_rows": 3,
            "flagged_nonzero_cashback_rows": 1, "refund_nonzero_cashback_rows": 1,
            "eligible_positive_2024_rows": 2, "eligible_positive_2024_cents": 3005,
            "logged_offer_rows": 3, "nonzero_cashback_2024_rows": 0,
            "nonzero_cashback_2025_logged_rows": 2, "nonzero_cashback_2025_unlogged_rows": 1,
        })

    def test_duplicate_offer_dimension_cannot_multiply_rows(self):
        with self.assertRaisesRegex(ValueError, "Duplicate category or offer key"):
            scan(self.fixture(duplicate_offer=True), 2)
