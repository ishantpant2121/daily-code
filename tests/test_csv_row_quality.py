"""Tests for streaming row-level CSV quality validation."""
import tempfile
import unittest
from pathlib import Path

from csv_inspector.row_quality import RowRule, RowQualityRules, validate_csv_rows


class StreamingRowQualityTests(unittest.TestCase):
    def setUp(self):
        self.paths = []

    def tearDown(self):
        for path in self.paths:
            path.unlink(missing_ok=True)

    def validate(self, content, rules, **options):
        handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False)
        with handle:
            handle.write(content)
        path = Path(handle.name)
        self.paths.append(path)
        return validate_csv_rows(path, rules, **options)

    def test_valid_rows_pass(self):
        report = self.validate(
            "id,email,score\n1,a@example.test,2.5\n2,b@example.test,8\n",
            RowQualityRules((
                RowRule("id", nullable=False, unique=True, pattern=r"[0-9]+"),
                RowRule("email", nullable=False, pattern=r"[^@]+@[^@]+\.[^@]+"),
                RowRule("score", min_value=0, max_value=10),
            )),
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.rows_checked, 2)

    def test_allowed_values_and_pattern_findings(self):
        report = self.validate(
            "status,code\nactive,AB12\npaused,bad\n",
            RowQualityRules((
                RowRule("status", allowed_values=("active", "inactive")),
                RowRule("code", pattern=r"[A-Z]{2}[0-9]{2}"),
            )),
        )
        self.assertEqual([f.code for f in report.findings], ["value_not_allowed", "pattern_mismatch"])

    def test_non_nullable_empty_value(self):
        report = self.validate('name\nAda\n""\n', RowQualityRules((RowRule("name", nullable=False),)))
        self.assertEqual([f.code for f in report.findings], ["null_not_allowed"])

    def test_uniqueness_reports_later_duplicate(self):
        report = self.validate("id\n1\n2\n1\n", RowQualityRules((RowRule("id", unique=True),)))
        self.assertEqual([(f.code, f.row_number) for f in report.findings], [("duplicate_value", 4)])

    def test_numeric_bounds_use_decimal_exactly(self):
        report = self.validate("amount\n0.10\n0.30\n", RowQualityRules((RowRule("amount", min_value="0.2"),)))
        self.assertEqual([(f.code, f.row_number) for f in report.findings], [("below_minimum", 2)])

    def test_missing_required_and_extra_columns(self):
        report = self.validate(
            "id,legacy\n1,x\n",
            RowQualityRules((RowRule("id"), RowRule("email")), allow_extra_columns=False),
        )
        self.assertEqual({f.code for f in report.findings}, {"missing_column", "unexpected_column"})

    def test_row_width_mismatch_is_reported(self):
        report = self.validate("id,name\n1,Ada\n2\n", RowQualityRules((RowRule("id"),)))
        self.assertEqual([f.code for f in report.findings], ["row_width_mismatch"])

    def test_findings_are_bounded_but_total_is_exact(self):
        report = self.validate(
            "status\nbad\nworse\nunknown\n",
            RowQualityRules((RowRule("status", allowed_values=("ok",)),)),
            max_findings=2,
        )
        self.assertEqual(len(report.findings), 2)
        self.assertEqual(report.total_findings, 3)
        self.assertEqual(report.truncated_findings, 1)

    def test_duplicate_headers_and_invalid_patterns_are_rejected(self):
        with self.assertRaises(ValueError):
            self.validate("id,id\n1,2\n", RowQualityRules((RowRule("id"),)))
        with self.assertRaises(ValueError):
            self.validate("id\n1\n", RowQualityRules((RowRule("id", pattern="["),)))

    def test_invalid_numeric_value_is_not_silently_ignored(self):
        with self.assertRaises(ValueError):
            self.validate("amount\nnot-a-number\n", RowQualityRules((RowRule("amount", min_value=0),)))

    def test_composite_key_uniqueness_reports_later_duplicate(self):
        report = self.validate(
            "country,account\nIN,100\nUS,100\nIN,100\n",
            RowQualityRules(
                (RowRule("country"), RowRule("account")),
                unique_together=(("country", "account"),),
            ),
        )
        self.assertEqual(
            [(f.code, f.row_number, f.column) for f in report.findings],
            [("duplicate_combination", 4, "country, account")],
        )

    def test_composite_key_ignores_rows_with_any_empty_component(self):
        report = self.validate(
            'country,account\nIN,100\nIN,""\nIN,""\n,100\n,100\n',
            RowQualityRules(
                (RowRule("country"), RowRule("account")),
                unique_together=(("country", "account"),),
            ),
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.rows_checked, 5)

    def test_composite_key_rules_are_validated(self):
        invalid = (
            (("id",),),
            (("id", "id"),),
            (("id", "missing"),),
            (("id", "id2"), ("id", "id2")),
        )
        for combinations in invalid:
            with self.subTest(combinations=combinations):
                with self.assertRaises(ValueError):
                    self.validate(
                        "id,id2\n1,2\n",
                        RowQualityRules(
                            (RowRule("id"), RowRule("id2")),
                            unique_together=combinations,
                        ),
                    )

    def test_multiple_composite_keys_are_checked_independently(self):
        report = self.validate(
            "country,account,email\nIN,1,a\nUS,1,a\nIN,1,b\n",
            RowQualityRules(
                (RowRule("country"), RowRule("account"), RowRule("email")),
                unique_together=(("country", "account"), ("account", "email")),
            ),
        )
        self.assertEqual(
            [f.column for f in report.findings],
            ["account, email", "country, account"],
        )

    def test_invalid_limits_and_delimiters(self):
        with self.assertRaises(ValueError):
            self.validate("id\n1\n", RowQualityRules(()), max_findings=0)
        with self.assertRaises(ValueError):
            self.validate("id\n1\n", RowQualityRules(()), delimiter="\n")


if __name__ == "__main__":
    unittest.main()
