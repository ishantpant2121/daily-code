"""Tests for declarative CSV quality contracts."""
import math
import tempfile
import unittest
from pathlib import Path

from csv_inspector import profile_csv
from csv_inspector.quality import ColumnRule, QualityRules, validate_profile


class CSVQualityTests(unittest.TestCase):
    def setUp(self):
        self.paths = []

    def tearDown(self):
        for path in self.paths:
            path.unlink(missing_ok=True)

    def profile(self, source):
        handle = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", suffix=".csv", delete=False
        )
        with handle:
            handle.write(source)
        path = Path(handle.name)
        self.paths.append(path)
        return profile_csv(path)

    def test_valid_contract_passes(self):
        profile = self.profile("id,amount\n1,10.5\n2,20\n")
        rules = QualityRules((
            ColumnRule("id", allowed_types=("integer",)),
            ColumnRule("amount", allowed_types=("integer", "number"),
                       min_value=0, max_value=100),
        ), ordered=True, min_rows=2, max_rows=2)
        report = validate_profile(profile, rules)
        self.assertTrue(report.passed)
        self.assertEqual(report.findings, ())

    def test_required_and_optional_columns(self):
        profile = self.profile("name\nAda\n")
        rules = QualityRules((
            ColumnRule("id"),
            ColumnRule("nickname", required=False),
        ))
        report = validate_profile(profile, rules)
        self.assertEqual([item.code for item in report.findings], ["missing_column"])

    def test_unexpected_columns_and_order(self):
        profile = self.profile("extra,name,id\n1,Ada,2\n")
        rules = QualityRules((
            ColumnRule("id"), ColumnRule("name")
        ), allow_extra_columns=False, ordered=True)
        codes = {item.code for item in validate_profile(profile, rules).findings}
        self.assertEqual(codes, {"unexpected_column", "column_order"})

    def test_nullability_and_null_fraction(self):
        profile = self.profile("email\na@example.test\n\n\n")
        rules = QualityRules((
            ColumnRule("email", nullable=False, max_null_fraction=0.25),
        ))
        codes = [item.code for item in validate_profile(profile, rules).findings]
        self.assertIn("null_not_allowed", codes)
        self.assertIn("null_fraction", codes)

    def test_numeric_bounds_use_observed_extrema(self):
        profile = self.profile("score\n1.25\n9.75\n")
        rules = QualityRules((ColumnRule("score", min_value=2, max_value=9),))
        codes = [item.code for item in validate_profile(profile, rules).findings]
        self.assertEqual(codes, ["below_minimum", "above_maximum"])

    def test_inferred_type_mismatch(self):
        profile = self.profile("active\ntrue\nfalse\n")
        rules = QualityRules((ColumnRule("active", allowed_types=("integer",)),))
        self.assertEqual(
            validate_profile(profile, rules).findings[0].code, "type_not_allowed"
        )

    def test_numeric_bounds_on_non_numeric_column_are_reported(self):
        profile = self.profile("name\nAda\nGrace\n")
        report = validate_profile(
            profile, QualityRules((ColumnRule("name", min_value=0),))
        )
        self.assertEqual(
            [finding.code for finding in report.findings],
            ["numeric_bound_not_applicable"],
        )

    def test_minimum_row_count(self):
        profile = self.profile("id\n1\n2\n")
        report = validate_profile(profile, QualityRules((), min_rows=3, max_rows=4))
        self.assertEqual([item.code for item in report.findings], ["min_rows"])

    def test_maximum_row_count(self):
        profile = self.profile("id\n1\n2\n")
        report = validate_profile(profile, QualityRules((), max_rows=1))
        self.assertEqual([item.code for item in report.findings], ["max_rows"])

    def test_structural_profile_issues_fail_contract(self):
        profile = self.profile("id,id\n1,2,3\n")
        report = validate_profile(profile, QualityRules((ColumnRule("id"),)))
        self.assertIn("structural_issues", {item.code for item in report.findings})

    def test_invalid_rules_are_rejected(self):
        profile = self.profile("id\n1\n")
        with self.assertRaises(ValueError):
            validate_profile(profile, QualityRules((
                ColumnRule("id"), ColumnRule("id")
            )))
        with self.assertRaises(ValueError):
            validate_profile(profile, QualityRules((
                ColumnRule("id", max_null_fraction=1.1),
            )))
        with self.assertRaises(ValueError):
            validate_profile(profile, QualityRules((
                ColumnRule("id", min_value=5, max_value=2),
            )))
        with self.assertRaises(ValueError):
            validate_profile(profile, QualityRules((), min_rows=3, max_rows=2))

    def test_null_fraction_rejects_non_finite_and_huge_values_cleanly(self):
        profile = self.profile("id\n1\n")
        invalid = (math.nan, math.inf, -math.inf, 10 ** 10000, -(10 ** 10000), True)
        for value in invalid:
            with self.subTest(value_type=type(value).__name__):
                with self.assertRaises(ValueError):
                    validate_profile(
                        profile,
                        QualityRules((ColumnRule("id", max_null_fraction=value),)),
                    )

    def test_null_fraction_accepts_exact_boundaries(self):
        profile = self.profile("id\n1\n")
        for value in (0, 0.0, 1, 1.0):
            with self.subTest(value=value):
                report = validate_profile(
                    profile,
                    QualityRules((ColumnRule("id", max_null_fraction=value),)),
                )
                self.assertTrue(report.passed)

    def test_non_profile_and_non_rules_are_rejected(self):
        profile = self.profile("id\n1\n")
        with self.assertRaises(TypeError):
            validate_profile(object(), QualityRules(()))
        with self.assertRaises(TypeError):
            validate_profile(profile, object())


if __name__ == "__main__":
    unittest.main()
