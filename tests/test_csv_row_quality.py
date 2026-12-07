"""Tests for streaming row-level CSV quality validation."""
import json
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

    def test_invalid_limits_and_delimiters(self):
        with self.assertRaises(ValueError):
            self.validate("id\n1\n", RowQualityRules(()), max_findings=0)
        with self.assertRaises(ValueError):
            self.validate("id\n1\n", RowQualityRules(()), delimiter="\n")


    def test_quoted_newlines_count_as_one_logical_record(self):
        report = self.validate(
            'id,note\n1,"first line\nsecond line"\n1,"third line\nfourth line"\n',
            RowQualityRules((RowRule("id", unique=True),)),
        )
        self.assertEqual(report.rows_checked, 2)
        self.assertEqual(
            [(finding.code, finding.row_number) for finding in report.findings],
            [("duplicate_value", 3)],
        )

    def test_unterminated_quoted_field_reports_malformed_csv(self):
        with self.assertRaisesRegex(ValueError, r"malformed CSV near physical line 2"):
            self.validate(
                'id,note\n1,"unterminated\n',
                RowQualityRules((RowRule("id"),)),
            )


    def test_composite_key_detects_duplicate_combinations_only(self):
        report = self.validate(
            "country,account\nIN,100\nUS,100\nIN,200\nIN,100\n",
            RowQualityRules(
                (RowRule("country"), RowRule("account")),
                unique_together=(("country", "account"),),
            ),
        )
        self.assertEqual(
            [(finding.code, finding.row_number, finding.column) for finding in report.findings],
            [("duplicate_composite_key", 5, "country, account")],
        )

    def test_composite_key_ignores_incomplete_values(self):
        report = self.validate(
            'country,account\nIN,100\nIN,""\nIN,""\n',
            RowQualityRules(
                (RowRule("country"), RowRule("account")),
                unique_together=(("country", "account"),),
            ),
        )
        self.assertTrue(report.passed)

    def test_multiple_composite_keys_are_checked_independently(self):
        report = self.validate(
            "country,account,email\nIN,1,a\nUS,1,b\nUK,2,a\n",
            RowQualityRules(
                (RowRule("country"), RowRule("account"), RowRule("email")),
                unique_together=(("country", "account"), ("email", "country")),
            ),
        )
        self.assertTrue(report.passed)

    def test_multiple_composite_keys_report_duplicates_independently(self):
        report = self.validate(
            "country,account,email\nIN,1,a\nUS,1,b\nIN,2,c\nUS,1,b\nIN,2,c\n",
            RowQualityRules(
                (RowRule("country"), RowRule("account"), RowRule("email")),
                unique_together=(("country", "account"), ("email", "country")),
            ),
        )
        self.assertEqual(
            [(finding.row_number, finding.column) for finding in report.findings],
            [
                (5, "country, account"),
                (5, "email, country"),
                (6, "country, account"),
                (6, "email, country"),
            ],
        )

    def test_invalid_composite_key_declarations_are_rejected(self):
        for keys in ((("id",),), (("id", "id"),), (("id", "missing"),), (("id", "name"), ("id", "name"))):
            with self.subTest(keys=keys):
                with self.assertRaises(ValueError):
                    self.validate("id,name\n1,Ada\n", RowQualityRules(
                        (RowRule("id"), RowRule("name")),
                        unique_together=keys,
                    ))


    def test_cross_column_comparison_reports_invalid_relationship(self):
        from csv_inspector.row_quality import RowComparison
        report = self.validate(
            "minimum,maximum\n1.10,2.20\n5,4\n4,3\n",
            RowQualityRules(
                (RowRule("minimum"), RowRule("maximum")),
                comparisons=(RowComparison("minimum", "<=", "maximum"),),
            ),
        )
        self.assertEqual(
            [(item.code, item.row_number, item.column) for item in report.findings],
            [("column_comparison_failed", 3, "minimum <= maximum"),
             ("column_comparison_failed", 4, "minimum <= maximum")],
        )

    def test_cross_column_comparisons_support_all_operators(self):
        from csv_inspector.row_quality import RowComparison
        cases = (("<", "1", "2", True), ("<=", "2", "2", True),
                 (">", "3", "2", True), (">=", "2", "2", True),
                 ("==", "2.0", "2.00", True), ("!=", "2", "3", True))
        for operator, left, right, expected in cases:
            with self.subTest(operator=operator):
                report = self.validate(
                    f"left,right\n{left},{right}\n",
                    RowQualityRules(
                        (RowRule("left"), RowRule("right")),
                        comparisons=(RowComparison("left", operator, "right"),),
                    ),
                )
                self.assertEqual(report.passed, expected)

    def test_cross_column_comparison_skips_incomplete_values(self):
        from csv_inspector.row_quality import RowComparison
        report = self.validate(
            'start,end\n1,2\n,""\n3,\n',
            RowQualityRules(
                (RowRule("start"), RowRule("end")),
                comparisons=(RowComparison("start", "<=", "end"),),
            ),
        )
        self.assertTrue(report.passed)

    def test_invalid_cross_column_comparison_contracts_are_rejected(self):
        from csv_inspector.row_quality import RowComparison
        invalid = (
            RowComparison("left", "<", "missing"),
            RowComparison("left", "approximately", "right"),
            RowComparison("left", "<", "left"),
            RowComparison("", "<", "right"),
        )
        for comparison in invalid:
            with self.subTest(comparison=comparison):
                with self.assertRaises(ValueError):
                    self.validate(
                        "left,right\n1,2\n",
                        RowQualityRules(
                            (RowRule("left"), RowRule("right")),
                            comparisons=(comparison,),
                        ),
                    )

    def test_cross_column_comparison_rejects_non_numeric_values(self):
        from csv_inspector.row_quality import RowComparison
        with self.assertRaisesRegex(ValueError, "must be a finite number"):
            self.validate(
                "start,end\ntoday,tomorrow\n",
                RowQualityRules(
                    (RowRule("start"), RowRule("end")),
                    comparisons=(RowComparison("start", "<=", "end"),),
                ),
            )


    def test_configured_missing_markers_apply_nullability(self):
        report = self.validate(
            "id\nNA\nNULL\n1\n",
            RowQualityRules(
                (RowRule("id", nullable=False),),
                missing_values=("", "NA", "NULL"),
            ),
        )
        self.assertEqual(
            [(item.code, item.row_number) for item in report.findings],
            [("null_not_allowed", 2), ("null_not_allowed", 3)],
        )

    def test_missing_markers_are_excluded_from_uniqueness(self):
        report = self.validate(
            "id\nNA\nNA\n1\n1\n",
            RowQualityRules(
                (RowRule("id", unique=True),),
                missing_values=("", "NA"),
            ),
        )
        self.assertEqual(
            [(item.code, item.row_number) for item in report.findings],
            [("duplicate_value", 5)],
        )

    def test_missing_markers_skip_composite_keys_and_comparisons(self):
        from csv_inspector.row_quality import RowComparison
        report = self.validate(
            "country,account,start,end\nIN,1,NA,2\nIN,1,1,2\n",
            RowQualityRules(
                (RowRule("country"), RowRule("account"), RowRule("start"), RowRule("end")),
                unique_together=(("country", "account"),),
                comparisons=(RowComparison("start", "<=", "end"),),
                missing_values=("", "NA"),
            ),
        )
        self.assertEqual(
            [(item.code, item.row_number) for item in report.findings],
            [("duplicate_composite_key", 3)],
        )

    def test_invalid_missing_value_configuration_is_rejected(self):
        for markers in (("", ""), ("NA", 1), ["", "NA"]):
            with self.subTest(markers=markers):
                with self.assertRaises(ValueError):
                    self.validate(
                        "id\n1\n",
                        RowQualityRules((RowRule("id"),), missing_values=markers),
                    )

    def test_empty_missing_marker_set_preserves_empty_strings_as_values(self):
        report = self.validate(
            'value\n""\n""\n',
            RowQualityRules(
                (RowRule("value", unique=True),),
                missing_values=(),
            ),
        )
        self.assertEqual(
            [(item.code, item.row_number) for item in report.findings],
            [("duplicate_value", 3)],
        )


    def test_report_json_is_versioned_and_round_trips(self):
        report = self.validate(
            "status\nbad\nworse\n",
            RowQualityRules((RowRule("status", allowed_values=("ok",)),)),
            max_findings=1,
        )
        payload = report.to_dict()
        self.assertEqual(payload["schema_version"], "1.0")
        self.assertEqual(payload["summary"], {
            "passed": False, "rows_checked": 2, "total_findings": 2,
            "stored_findings": 1, "truncated_findings": 1,
        })
        self.assertEqual(json.loads(report.to_json()), payload)
        self.assertEqual(json.loads(report.to_json(indent=None)), payload)

    def test_report_json_preserves_truncation_and_null_fields(self):
        report = self.validate(
            "id,legacy\n1,x\n2,y\n",
            RowQualityRules(
                (RowRule("id"), RowRule("email")),
                allow_extra_columns=False,
            ),
            max_findings=1,
        )
        payload = json.loads(report.to_json())
        self.assertEqual(payload["summary"]["truncated_findings"], 1)
        self.assertIsNone(payload["findings"][0]["row_number"])
        self.assertEqual(payload["findings"][0]["column"], "email")

    def test_report_json_rejects_invalid_indent(self):
        report = self.validate("id\n1\n", RowQualityRules((RowRule("id"),)))
        for indent in (-1, True, 1.5, object()):
            with self.subTest(indent=indent):
                with self.assertRaises(ValueError):
                    report.to_json(indent=indent)



if __name__ == "__main__":
    unittest.main()
