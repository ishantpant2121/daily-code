"""Tests for multi-file row-quality validation."""
import json
import tempfile
import unittest
from pathlib import Path

from csv_inspector.batch import validate_csv_files
from csv_inspector.row_quality import RowQualityRules, RowRule


class BatchRowQualityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def write(self, name, content):
        path = self.root / name
        path.write_text(content, encoding="utf-8", newline="")
        return path

    def test_aggregates_valid_and_invalid_files_in_input_order(self):
        first = self.write("first.csv", "id\n1\n2\n")
        second = self.write("second.csv", "id\n1\n1\n")
        report = validate_csv_files(
            [first, second],
            RowQualityRules((RowRule("id", unique=True),)),
        )
        self.assertFalse(report.passed)
        self.assertEqual((report.files_checked, report.files_failed), (2, 1))
        self.assertEqual(report.rows_checked, 4)
        self.assertEqual(report.total_findings, 1)
        self.assertEqual([item.path for item in report.files], [str(first), str(second)])
        self.assertTrue(report.files[0].passed)
        self.assertFalse(report.files[1].passed)

    def test_one_missing_file_does_not_stop_later_files(self):
        valid = self.write("valid.csv", "id\n1\n")
        missing = self.root / "missing.csv"
        report = validate_csv_files(
            [missing, valid],
            RowQualityRules((RowRule("id", required=False),)),
        )
        self.assertEqual((report.files_checked, report.files_failed), (1, 1))
        self.assertIsNotNone(report.files[0].error)
        self.assertTrue(report.files[1].passed)

    def test_findings_remain_bounded_per_file(self):
        first = self.write("a.csv", "status\nbad\nworse\n")
        second = self.write("b.csv", "status\nno\n")
        report = validate_csv_files(
            [first, second],
            RowQualityRules((RowRule("status", allowed_values=("ok",)),)),
            max_findings=1,
        )
        self.assertEqual(report.total_findings, 3)
        self.assertEqual(
            [item.report.truncated_findings for item in report.files],
            [1, 0],
        )

    def test_json_round_trip_contains_aggregate_and_file_reports(self):
        valid = self.write("valid.csv", "id\n1\n")
        report = validate_csv_files([valid], RowQualityRules((RowRule("id"),)))
        payload = json.loads(report.to_json())
        self.assertEqual(payload["schema_version"], "1.0")
        self.assertEqual(payload["summary"]["files_checked"], 1)
        self.assertTrue(payload["summary"]["passed"])
        self.assertEqual(payload["files"][0]["report"]["summary"]["rows_checked"], 1)
        self.assertEqual(json.loads(report.to_json(indent=None)), payload)

    def test_empty_input_and_single_path_are_rejected(self):
        rules = RowQualityRules(())
        with self.assertRaises(ValueError):
            validate_csv_files([], rules)
        with self.assertRaises(TypeError):
            validate_csv_files("one.csv", rules)

    def test_invalid_rules_are_reported_for_each_input(self):
        path = self.write("valid.csv", "id\\n1\\n")
        report = validate_csv_files([path], RowQualityRules((), missing_values=["NA"]))
        self.assertEqual(report.files_failed, 1)
        self.assertIn("missing_values", report.files[0].error)


if __name__ == "__main__":
    unittest.main()
